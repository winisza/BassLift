"""Ewaluacja transkrypcji BassLift na zestawach z ground truth.

    python eval/make_synthetic.py                      # raz: zestaw syntetyczny
    python eval/evaluate.py                            # wszystkie zestawy, CREPE
    python eval/evaluate.py --engine pyin --dataset synthetic
    python eval/evaluate.py --baseline sciezka/do/starego/server.py

Zestawy (eval/data/):
  synthetic/    — eval/make_synthetic.py (nuty, beaty, pierwsze miary, odstrojenie)
  babyslakh_16k/ — 20 utworów Slakh2100 z MIDI: https://zenodo.org/records/4603870
  idmt_bass_single/ — 17 linii nagranych na prawdziwym basie (sam bas, bez miksu), z struną,
                   progiem i techniką gry: https://zenodo.org/records/7544099 (CC BY-NC-ND 4.0;
                   rozpakuj zip do tego katalogu)

Metryki (mir_eval): F1 nut (onset ±50 ms, wysokość ±50 centów) przed i po
kwantyzacji, F-measure beatów i pierwszych miar (±70 ms), metrum, błąd tempa.
Separacja Demucs i tory wysokości są cache'owane w eval/cache/ (--fresh = od nowa).
Syntetyka domyślnie używa czystej ścieżki basu (--separation oracle): Demucs myli
syntetyczny pluck z „innymi” instrumentami, a ten zestaw ma mierzyć transkrypcję i rytm.
"""
import argparse
import importlib.util
import json
import logging
import os
import pickle
import sys
import time
from pathlib import Path

# CPU: przewidywalne zużycie RAM i powtarzalne wyniki (BASSLIFT_DEVICE=mps, żeby liczyć na GPU)
os.environ.setdefault("BASSLIFT_DEVICE", "cpu")

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mir_eval  # noqa: E402

from basslift import separation, transcribe as tr  # noqa: E402

DATA = ROOT / "eval" / "data"
CACHE = ROOT / "eval" / "cache"
log = logging.getLogger("basslift")


# ────────────────────────────────────────────────
# Zestawy danych
# ────────────────────────────────────────────────
def load_synthetic():
    for d in sorted((DATA / "synthetic").glob("*/")):
        if not (d / "truth.json").exists():
            continue
        truth = json.loads((d / "truth.json").read_text())
        truth["oracle_bass"] = [d / "bass.wav"]
        yield "synthetic", d.name, d / "mix.wav", truth


def load_babyslakh():
    import pretty_midi
    import yaml
    for d in sorted((DATA / "babyslakh_16k").glob("Track*/")):
        meta = yaml.safe_load((d / "metadata.yaml").read_text())
        # flagi audio_rendered/midi_saved w BabySlakh bywają false mimo plików — patrz na pliki
        bass_stems = [k for k, v in meta["stems"].items()
                      if v.get("inst_class") == "Bass" and (d / "stems" / f"{k}.wav").exists()
                      and (d / "MIDI" / f"{k}.mid").exists()]
        if not bass_stems:
            continue
        notes = []
        for k in bass_stems:
            for inst in pretty_midi.PrettyMIDI(str(d / "MIDI" / f"{k}.mid")).instruments:
                # MIDI basu w Slakh jest w wysokości zapisanej — audio brzmi oktawę niżej
                # (sprawdzone pyin na czystych ścieżkach: różnica dokładnie -12)
                notes += [{"start": n.start, "end": n.end, "pitch": n.pitch - 12} for n in inst.notes]
        pm = pretty_midi.PrettyMIDI(str(d / "all_src.mid"))
        time_sigs = [(ts.time, ts.numerator) for ts in pm.time_signature_changes if ts.denominator == 4]
        yield "babyslakh", d.name, d / "mix.wav", {
            "notes": sorted(notes, key=lambda n: n["start"]),
            "beats": pm.get_beats().tolist(),
            "downbeats": pm.get_downbeats().tolist(),
            "time_sig": time_sigs[0][1] if time_sigs else 4,
            "time_sigs": time_sigs,
            "bpm": float(np.median(60 / np.diff(pm.get_beats()))),
            "oracle_bass": [d / "stems" / f"{k}.wav" for k in bass_stems],
        }


def load_idmt():
    """IDMT-SMT-Bass-Single-Track: sam bas, więc mierzy transkrypcję i palcowanie, nie separację.
    Martwe nuty (DN) nie mają wysokości — aplikacja ich nie zapisuje, więc nie liczą się do F1."""
    import xml.etree.ElementTree as ET
    root = DATA / "idmt_bass_single"
    for f in sorted((root / "annotation").glob("*.xml")):
        r = ET.parse(f).getroot()
        notes = []
        for e in r.findall("transcription/event"):
            if e.findtext("expressionStyle") == "DN":
                continue
            notes.append({"start": float(e.findtext("onsetSec")), "end": float(e.findtext("offsetSec")),
                          "pitch": int(e.findtext("pitch")),
                          "string": int(e.findtext("stringNumber")) - 1,  # 1 = E -> 0 jak w aplikacji
                          "fret": int(e.findtext("fretNumber")),
                          "style": e.findtext("expressionStyle"), "pluck": e.findtext("excitationStyle")})
        rows = [line.split(",") for line in (root / "misc" / "beats_csv" / f"{f.stem}_beats.csv").read_text().split()]
        beats = [float(t) for t, _ in rows]
        counts = [int(lab.split(".")[1]) for _, lab in rows]
        audio = root / "audio" / f"{f.stem}.wav"
        yield "idmt", f.stem, audio, {
            "notes": sorted(notes, key=lambda n: n["start"]),
            "beats": beats,
            "downbeats": [t for t, c in zip(beats, counts) if c == 1],
            "time_sig": max(counts),
            "bpm": float(np.median(60 / np.diff(beats))),
            "oracle_bass": [audio],
            "tuning_midi": [int(x) for x in r.findtext("globalParameter/instrumentTuning").split(",")],
        }


def load_npz(name, crop=None):
    """Zbiory z train/ (synth.py, prepare_filobass.py): bas z separacji albo z syntezy, bez miksu."""
    for f in sorted((DATA / "train" / name).glob("*.npz")):
        d = np.load(f)
        info = json.loads(str(d["info"]))
        audio = f.with_suffix(".wav")
        if not audio.exists():
            sf.write(audio, d["bass"], 16000)
        techs = ["normal", "slap", "pop", "dead", "legato", "slide", "harmonic"]
        notes = [{"start": float(a), "end": float(b), "pitch": int(p), "tech": techs[int(k)] if k >= 0 else None}
                 for a, b, p, k, *_ in d["notes"]]
        beats = info.get("beats", [])
        yield name, f.stem, audio, {
            "notes": [n for n in notes if n["tech"] != "dead"], "dead": [n for n in notes if n["tech"] == "dead"],
            "beats": beats, "downbeats": info.get("downbeats") or beats[::info.get("bpb", 4)],
            "time_sig": info.get("bpb", 4), "bpm": info.get("bpm", 0.0), "oracle_bass": [audio]}


# filobass: 13 prawdziwych nagrań jazzowych (kontrabas po separacji), basiści nieobecni w zbiorze uczącym
DATASETS = {"synthetic": load_synthetic, "babyslakh": load_babyslakh, "idmt": load_idmt,
            "filobass": lambda: load_npz("filo_test"), "techniques": lambda: load_npz("synth_test")}
CROPPED = {"babyslakh", "filo_test"}   # długie utwory: liczymy fragment --crop


# ────────────────────────────────────────────────
# Cache: separacja i kosztowna analiza
# ────────────────────────────────────────────────
def read_crop(path, crop):
    info = sf.info(str(path))
    t0, t1 = crop if crop else (0, None)
    start = int(t0 * info.samplerate)
    stop = int(t1 * info.samplerate) if t1 else None
    return sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=True)


def crop_truth(truth, crop):
    """Ground truth przycięty do okna [t0, t1) i przesunięty tak, by okno zaczynało się od 0 s."""
    if not crop:
        return truth
    t0, t1 = crop
    shift = lambda xs: [x - t0 for x in xs if t0 <= x < t1]
    in_force = [n for t, n in truth.get("time_sigs", []) if t <= t0 + 0.1]  # metrum w oknie
    return {**truth, "time_sig": in_force[-1] if in_force else truth["time_sig"],
            "dead": [n for n in truth.get("dead", []) if t0 <= n["start"] < t1],
            "notes": [{**n, "start": n["start"] - t0, "end": min(n["end"], t1) - t0}
                      for n in truth["notes"] if t0 <= n["start"] < t1 - 0.05],
            "beats": shift(truth["beats"]), "downbeats": shift(truth["downbeats"])}


def separated(d, mix_path, truth, mode, crop, fresh, model="htdemucs"):
    if mode == "oracle":  # czysty bas z danych, reszta = miks - bas
        bass, sr = read_crop(truth["oracle_bass"][0], crop)
        for extra in truth["oracle_bass"][1:]:
            bass = bass + read_crop(extra, crop)[0]
        mix, _ = read_crop(mix_path, crop)
        n = min(len(mix), len(bass))
        return truth["oracle_bass"][0], bass[:n], mix[:n] - bass[:n], sr
    bass_p, rest_p, src_p = d / "bass.wav", d / "rest.wav", d / "source.wav"
    if fresh or not src_p.exists():
        if not (d / "mix.wav").exists() or fresh:
            mix, sr = read_crop(mix_path, crop)
            sf.write(d / "mix.wav", mix, sr)
        sr, stems = separation.separate(d / "mix.wav", model, target="bass")
        bass, rest = separation.two_stems(stems, "bass")
        source, fallback = separation.bass_for_transcription(stems, sr)  # jak w server.py
        separation.save_wav(bass_p, bass, sr)
        separation.save_wav(rest_p, rest, sr)
        separation.save_wav(src_p, source, sr)
        (d / "fallback").write_text("1") if fallback else (d / "fallback").unlink(missing_ok=True)
    bass, sr = sf.read(bass_p, dtype="float32")
    rest, _ = sf.read(rest_p, dtype="float32")
    source, _ = sf.read(src_p, dtype="float32")
    return bass_p, source, bass + rest - source, sr


def cached(path: Path, fresh, compute):
    if not fresh and path.exists():
        return pickle.loads(path.read_bytes())
    value = compute()
    path.write_bytes(pickle.dumps(value))
    return value


# ────────────────────────────────────────────────
# Metryki
# ────────────────────────────────────────────────
def pitched(notes):
    """Bez martwych nut (x) — nie mają wysokości, więc nie liczą się do F1."""
    return [n for n in notes if n.get("tech") != "dead"]


def note_scores(ref, est):
    est = pitched(est)
    if not est or not ref:
        return 0.0, 0.0, 0.0
    to_iv = lambda ns: np.array([[n["start"], max(n["end"], n["start"] + 1e-3)] for n in ns])
    to_hz = lambda ns: np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in ns])
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        to_iv(ref), to_hz(ref), to_iv(est), to_hz(est), onset_tolerance=0.05, offset_ratio=None)
    return p, r, f


def beat_scores(truth, grid):
    ref_b, ref_db = np.array(truth["beats"]), np.array(truth["downbeats"])
    period = np.median(np.diff(ref_b))
    keep = (grid.times >= ref_b[0] - period / 2) & (grid.times <= ref_b[-1] + period / 2)
    est_b = grid.times[keep]
    est_db = grid.times[keep & (np.mod(grid.positions, grid.beats_per_bar) == 0)]
    return (mir_eval.beat.f_measure(ref_b, est_b),
            mir_eval.beat.f_measure(ref_db, est_db) if len(ref_db) > 1 else float("nan"))


# ────────────────────────────────────────────────
# Zapis: pozycja w takcie, długość, przesunięcie kresek taktowych
# ────────────────────────────────────────────────
def gt_bar_positions(truth, times):
    """Czasy -> (pozycja w beatach GT, pozycja w takcie GT) według beatów i pierwszych miar GT."""
    from basslift.rhythm import _interp
    beats = np.asarray(truth["beats"], float)
    idx = np.arange(len(beats), dtype=float)
    pos = np.asarray(_interp(np.asarray(times, float), beats, idx), float)
    db = np.unique(np.round(_interp(np.asarray(truth["downbeats"], float), beats, idx)).astype(int))
    bpb = truth["time_sig"]
    k = np.searchsorted(db, pos + 1e-6, side="right") - 1
    in_bar = np.where(k >= 0, pos - db[np.maximum(k, 0)], np.mod(pos - (db[0] if len(db) else 0), bpb))
    return pos, in_bar


def snap_written(x):
    """Pozycja/długość GT w beatach -> najbliższa szesnastka albo triola szesnastkowa."""
    x = np.asarray(x, float)
    q16, q6 = np.round(x * 4) / 4, np.round(x * 6) / 6
    return np.where(np.abs(x - q16) <= np.abs(x - q6) + 1e-9, q16, q6)


def match_pairs(ref, est, onset_tol=0.05):
    """Pary (i_ref, i_est) dopasowane jak w F1 nut (onset ±50 ms, wysokość ±50 centów)."""
    if not ref or not est:
        return []
    to_iv = lambda ns: np.array([[n["start"], max(n["end"], n["start"] + 1e-3)] for n in ns])
    to_hz = lambda ns: np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in ns])
    return mir_eval.transcription.match_notes(to_iv(ref), to_hz(ref), to_iv(est), to_hz(est),
                                              onset_tolerance=onset_tol, offset_ratio=None)


def notation_scores(truth, result):
    """Dla nut trafionych w czasie: czy zapis (miejsce w takcie, długość) zgadza się z GT.
    pos_ok — miejsce w takcie jak w GT; pos_ok_shift — po przesunięciu kresek o najlepszą
    stałą liczbę beatów (czyli błędy, których nie naprawi przesunięcie taktu);
    bar_shift — to przesunięcie w beatach (0 = kreski taktowe na miejscu)."""
    ref, est = truth["notes"], pitched(result.notes)
    pairs = match_pairs(ref, est)
    out = {"pos_ok": float("nan"), "pos_ok_shift": float("nan"), "dur_ok": float("nan"), "bar_shift": float("nan")}
    if len(pairs) < 4 or not truth.get("beats"):
        return out
    ri = np.array([i for i, _ in pairs]); ei = np.array([j for _, j in pairs])
    ref_s = np.array([n["start"] for n in ref])
    # monofonia jak w aplikacji: nuta GT kończy się najpóźniej przy następnej
    ref_e = np.array([min(n["end"], ref_s[k + 1] if k + 1 < len(ref) else n["end"]) for k, n in enumerate(ref)])
    pos_s, in_bar = gt_bar_positions(truth, ref_s[ri])
    pos_e, _ = gt_bar_positions(truth, ref_e[ri])
    gt_in_bar = snap_written(in_bar)
    gt_len = np.maximum(snap_written(pos_e - pos_s), 0.25)
    bpb_est, bpb_gt = result.grid.beats_per_bar, truth["time_sig"]
    est_in_bar = np.mod([est[j]["beat"] for j in ei], bpb_est)
    est_len = np.array([est[j]["beats"] for j in ei])
    same = lambda a, b: np.abs(a - b) < 0.02
    out["dur_ok"] = float(np.mean(np.abs(est_len - gt_len) < 0.13))
    if bpb_est != bpb_gt:  # inne metrum: miejsce w takcie nie ma wspólnej miary
        out["pos_ok"] = out["pos_ok_shift"] = 0.0
        return out
    out["pos_ok"] = float(np.mean(same(est_in_bar, np.mod(gt_in_bar, bpb_gt))))
    shifts = np.arange(0, bpb_gt * 4) / 4  # co szesnastkę
    hits = [np.mean(same(est_in_bar, np.mod(gt_in_bar + k, bpb_gt))) for k in shifts]
    best = int(np.argmax(hits))
    out["pos_ok_shift"] = float(hits[best])
    out["bar_shift"] = float(shifts[best]) if hits[best] > out["pos_ok"] + 1e-9 else 0.0
    return out


def run_track(dataset, name, mix_path, truth, engine, separation_mode, crop, fresh, model="htdemucs"):
    """Separacja + analiza (z cache) + transkrypcja. Zwraca kontekst do metryk i diagnozy."""
    mode = separation_mode or ("demucs" if dataset == "babyslakh" else "oracle")
    crop = crop if dataset in CROPPED else None  # syntetyka i IDMT są krótkie
    tag = (mode if mode == "oracle" or model == "htdemucs" else model) + (f"_{crop[0]:g}-{crop[1]:g}s" if crop else "")
    d = CACHE / dataset / name / tag
    d.mkdir(parents=True, exist_ok=True)
    bass_p, bass, rest, sr = separated(d, mix_path, truth, mode, crop, fresh, model)
    truth = crop_truth(truth, crop)
    from basslift import rhythm
    act = cached(d / "beat_act.pkl", fresh, lambda: rhythm.detect_beats(tr.to_mono(bass + rest), sr))
    grid = rhythm.build_grid(*rhythm.beats_from_activations(act), len(bass) / sr)  # zawsze świeży
    t0 = time.time()
    fb = "_fallback" if (d / "fallback").exists() else ""  # inne źródło -> inny cache wysokości
    track = None if engine == "bassnet" else cached(  # BassNet liczy się w sekundę — bez cache
        d / f"pitch_{engine}{fb}.pkl", fresh,
        lambda: (tr.track_pitch_pyin if engine == "pyin" else tr.track_pitch_crepe)(tr.to_mono(bass), sr, 40))
    analysis = tr.analyze(bass, sr, engine=engine, grid=grid, track=track)
    result = tr.finish(analysis)
    return {"dataset": dataset, "name": name, "truth": truth, "result": result, "analysis": analysis,
            "bass_p": bass_p, "fallback": bool(fb), "sec": round(time.time() - t0, 1), "mode": mode}


def evaluate_track(dataset, name, mix_path, truth, engine, separation_mode, crop, fresh, baseline,
                   model="htdemucs"):
    ctx = run_track(dataset, name, mix_path, truth, engine, separation_mode, crop, fresh, model)
    truth, result, bass_p, fb = ctx["truth"], ctx["result"], ctx["bass_p"], ctx["fallback"]
    t0 = time.time() - ctx["sec"]
    ref = truth["notes"]
    row = {
        "dataset": dataset, "track": name, "ref_notes": len(ref), "notes": len(result.notes),
        "F_raw": note_scores(ref, result.raw_notes)[2],
        "F_final": note_scores(ref, result.notes)[2],
        "P_final": note_scores(ref, result.notes)[0],
        "R_final": note_scores(ref, result.notes)[1],
        "bpm": result.grid.bpm, "bpm_true": truth["bpm"],
        "meter_ok": int(result.grid.beats_per_bar == truth["time_sig"]),
        "tuning": result.tuning_cents, "tuning_true": truth.get("tuning_cents"),
        "fallback": int(bool(fb)),
    }
    if len(truth.get("beats") or []) > 3:
        row["beat_F"], row["downbeat_F"] = beat_scores(truth, result.grid)
        row.update(notation_scores(truth, result))
    if row["bpm_true"] and truth.get("beats"):
        row["bpm_err_%"] = 100 * abs(row["bpm"] - row["bpm_true"]) / row["bpm_true"]
    if baseline:
        fn = baseline.transcribe_bass_crepe if engine == "crepe" else baseline.transcribe_bass
        notes, bpm, _, ts = fn(bass_p, 40, "16")
        row["base_F_final"] = note_scores(ref, notes)[2]
        row["base_bpm_err_%"] = 100 * abs(bpm - truth["bpm"]) / truth["bpm"]
        row["base_meter_ok"] = int(ts == truth["time_sig"])
    row["sec"] = round(time.time() - t0, 1)
    return row


COLUMNS = ["notes", "F_raw", "F_final", "P_final", "R_final", "beat_F", "downbeat_F",
           "meter_ok", "bpm_err_%", "pos_ok", "pos_ok_shift", "bar_shift", "dur_ok",
           "base_F_final", "base_bpm_err_%", "base_meter_ok"]


def print_table(rows):
    cols = [c for c in COLUMNS if any(c in r for r in rows)]
    head = f"{'utwór':24s}" + "".join(f"{c:>15s}" for c in cols)
    print(head)
    fmt = lambda v: f"{v:15.2f}" if isinstance(v, float) else f"{v:15d}"
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        sub = [r for r in rows if r["dataset"] == ds]
        for r in sub:
            print(f"{r['track'][:24]:24s}" + "".join(fmt(r[c]) if c in r else " " * 15 for c in cols))
        means = {c: float(np.nanmean([r[c] for r in sub if c in r])) for c in cols}
        print(f"{'ŚREDNIA ' + ds:24s}" + "".join(f"{means[c]:15.2f}" for c in cols))
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), action="append")
    ap.add_argument("--engine", choices=list(tr.ENGINES), default=tr.DEFAULT_ENGINE)
    ap.add_argument("--separation", choices=["demucs", "oracle"],
                    help="źródło basu (domyślnie: oracle dla syntetyki, demucs dla Slakh)")
    ap.add_argument("--demucs-model", default="bs_roformer_sw", help="np. htdemucs")
    ap.add_argument("--baseline", type=Path, help="stary server.py do porównania")
    ap.add_argument("--limit", type=int, help="maks. liczba utworów na zestaw")
    ap.add_argument("--crop", type=float, nargs=2, default=[30, 90], metavar=("OD", "DO"),
                    help="fragment utworów Slakh w sekundach (domyślnie 30 90); --full = całość")
    ap.add_argument("--full", action="store_true", help="całe utwory zamiast fragmentu")
    ap.add_argument("--fresh", action="store_true", help="przelicz separację i analizę")
    ap.add_argument("--json", type=Path, help="zapisz wyniki do pliku")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    baseline = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("baseline_server", args.baseline)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        logging.getLogger("basslift").setLevel(logging.WARNING)
        # Stary kod liczył CREPE batchem 2048 (~76 GB RAM) — przytnij batch i uszanuj BASSLIFT_DEVICE
        import torchcrepe
        predict = torchcrepe.predict
        torchcrepe.predict = lambda *a, **k: predict(*a, **{**k, "batch_size": min(k.get("batch_size") or 32, 32)})
        baseline._torch_device = separation.torch_device

    rows = []
    for ds in args.dataset or list(DATASETS):
        tracks = list(DATASETS[ds]())
        if not tracks:
            print(f"(brak danych: eval/data/{ds} — patrz nagłówek pliku)")
        for spec in tracks[:args.limit]:
            rows.append(evaluate_track(*spec, args.engine, args.separation,
                                      None if args.full else tuple(args.crop), args.fresh, baseline,
                                      args.demucs_model))
            r = rows[-1]
            print(f"  {r['dataset']}/{r['track']}: F_final={r['F_final']:.2f} ({r['sec']} s)", file=sys.stderr)
    if rows:
        print_table(rows)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
