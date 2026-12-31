"""Diagnoza błędów transkrypcji: gdzie ginie F1 nut i co by dała naprawa.

    python eval/diagnose.py --dataset babyslakh --demucs-model bs_roformer_sw
    python eval/diagnose.py --dataset babyslakh --separation oracle
    python eval/diagnose.py --dataset idmt

Każda zgubiona (FN) i nadmiarowa (FP) nuta dostaje przyczynę (kategorie niżej), a dla
każdej kategorii liczony jest zysk F1, gdyby jej błędy zniknęły. Do tego:
  - przegląd suwaka pewności (który domyślny próg jest najlepszy),
  - czy pewność / długość / głośność nuty przewiduje, że nuta jest błędna (AUC),
  - palcowanie (IDMT: struna i próg od człowieka) — sam algorytm na nutach GT.
Separacja i tory wysokości idą z cache evaluate.py (eval/cache/).
"""
import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from basslift import notation, transcribe as tr  # noqa: E402

ONSET_TOL = 0.05
NEAR_ONSET = 0.15   # s — ta sama wysokość, ale początek dalej niż tolerancja F1

# kolejność = kolejność w raporcie
CATEGORIES = {
    "oktawa": "wysokość o oktawę (tor albo nuta)",
    "wysokość ±1–2": "wysokość o 1–2 półtony",
    "wysokość inna": "inna wysokość (kwarta, kwinta…)",
    "początek": "dobra wysokość, początek 50–150 ms obok",
    "sklejone": "powtórzenie sklejone z poprzednią nutą",
    "przykryta": "przykryta przez sąsiednią nutę innej wysokości",
    "wchłonięta": "tor ma dobrą wysokość, ale nuta nie powstała",
    "pod progiem": "tor ma dobrą wysokość poniżej progu pewności",
    "tor: brak": "tor nie widzi tej wysokości (separacja / CREPE)",
    "dublet": "nadmiarowa nuta tej samej wysokości w trakcie nuty",
    "w trakcie innej": "nadmiarowa nuta innej wysokości w trakcie nuty",
    "duch": "nuta tam, gdzie bas nie gra",
}


def pitch_track(ctx):
    """Tor wysokości do diagnozy; dla BassNet odtworzony z jego wyniku (najlepsza wysokość w klatce)."""
    a = ctx["analysis"]
    if not getattr(a, "pred", None):
        return a.track
    from basslift import bassnet
    logp = a.pred["pitch"].astype(np.float32)
    return tr.PitchTrack(times=np.arange(len(logp)) / bassnet.FPS * a.pred["rate"],
                         midi=logp[:, :-1].argmax(1) + bassnet.PITCH_LO + a.pred["tuning"],
                         confidence=1 - np.exp(logp[:, -1]), threshold=0.5, latency=0.0, engine="bassnet")


def _f(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def classify(ref, est, track, tuning):
    """-> (tp, lista zdarzeń {cat, fn, fp, ref?, est?}). Zdarzenie z fn=fp=1 to para
    (zgubiona nuta GT + nadmiarowa nuta w tym samym miejscu)."""
    pairs = ev.match_pairs(ref, est, ONSET_TOL)
    m_ref = {i for i, _ in pairs}
    m_est = {j for _, j in pairs}
    est_of_ref = {i: j for i, j in pairs}
    fn = [i for i in range(len(ref)) if i not in m_ref]
    fp = set(j for j in range(len(est)) if j not in m_est)
    events = []

    # 1) pary w tym samym miejscu: błąd wysokości
    for i in fn[:]:
        r = ref[i]
        cands = [j for j in fp if abs(est[j]["start"] - r["start"]) <= ONSET_TOL]
        if not cands:
            continue
        j = min(cands, key=lambda j: abs(est[j]["start"] - r["start"]))
        d = abs(est[j]["pitch"] - r["pitch"])
        cat = "oktawa" if d in (12, 24, 36) else "wysokość ±1–2" if d <= 2 else "wysokość inna"
        events.append({"cat": cat, "fn": 1, "fp": 1, "ref": i, "est": j})
        fn.remove(i)
        fp.discard(j)

    # 2) ta sama wysokość, początek trochę obok
    for i in fn[:]:
        r = ref[i]
        cands = [j for j in fp if est[j]["pitch"] == r["pitch"] and abs(est[j]["start"] - r["start"]) <= NEAR_ONSET]
        if cands:
            j = min(cands, key=lambda j: abs(est[j]["start"] - r["start"]))
            events.append({"cat": "początek", "fn": 1, "fp": 1, "ref": i, "est": j})
            fn.remove(i)
            fp.discard(j)

    # 3) pozostałe zgubione: co jest w tym miejscu w nutach i w torze wysokości
    t = track.times
    midi = track.midi - tuning
    for i in fn:
        r = ref[i]
        covering = [n for n in est if n["start"] <= r["start"] - ONSET_TOL and n["end"] >= r["start"] + 0.03]
        if covering:
            cat = "sklejone" if any(n["pitch"] == r["pitch"] for n in covering) else "przykryta"
        else:
            lo, hi = r["start"] + 0.02, max(r["end"], r["start"] + 0.06)
            body = (t >= lo) & (t < hi)
            dev = np.abs(np.nan_to_num(midi[body], nan=-99) - r["pitch"])
            conf = track.confidence[body]
            right = dev < 0.5
            octave = np.abs(dev - 12) < 0.5
            if np.any(right & (conf >= track.threshold)):
                cat = "wchłonięta"
            elif right.mean() >= 0.3 if right.size else False:
                cat = "pod progiem"
            elif np.any(octave & (conf >= track.threshold)):
                cat = "oktawa"
            else:
                cat = "tor: brak"
        events.append({"cat": cat, "fn": 1, "fp": 0, "ref": i})

    # 4) pozostałe nadmiarowe
    for j in sorted(fp):
        e = est[j]
        over = [k for k, r in enumerate(ref) if r["start"] < e["end"] and r["end"] > e["start"]]
        if any(ref[k]["pitch"] == e["pitch"] for k in over):
            cat = "dublet"
        elif any(abs(ref[k]["pitch"] - e["pitch"]) in (12, 24) for k in over):
            cat = "oktawa"
        elif over:
            cat = "w trakcie innej"
        else:
            cat = "duch"
        events.append({"cat": cat, "fn": 0, "fp": 1, "est": j})
    return len(pairs), events


def breakdown(contexts):
    """Średnie (po utworach) F1, udziały kategorii i zysk F1 po naprawie kategorii."""
    per_cat_gain = defaultdict(list)
    counts = Counter()
    n_ref = n_est = 0
    f_base = []
    for ctx in contexts:
        ref, est = ctx["truth"]["notes"], ev.pitched(ctx["result"].notes)
        tuning = ctx["result"].tuning_cents / 100
        tp, events = classify(ref, est, pitch_track(ctx), tuning)
        fp = sum(e["fp"] for e in events)
        fn = sum(e["fn"] for e in events)
        assert tp + fn == len(ref) and tp + fp == len(est), (ctx["name"], tp, fn, fp, len(ref), len(est))
        f0 = _f(tp, fp, fn)
        f_base.append(f0)
        n_ref += len(ref)
        n_est += len(est)
        by = defaultdict(lambda: [0, 0])
        for e in events:
            by[e["cat"]][0] += e["fn"]
            by[e["cat"]][1] += e["fp"]
            counts[(e["cat"], "fn")] += e["fn"]
            counts[(e["cat"], "fp")] += e["fp"]
        for cat in CATEGORIES:
            dfn, dfp = by[cat]
            per_cat_gain[cat].append(_f(tp + dfn, fp - dfp, fn - dfn) - f0)
        ctx["events"] = events
    return {"F": float(np.mean(f_base)), "n_ref": n_ref, "n_est": n_est,
            "cats": {c: {"fn": counts[(c, "fn")], "fp": counts[(c, "fp")],
                         "gain": float(np.mean(per_cat_gain[c]))} for c in CATEGORIES}}


def print_breakdown(title, b):
    print(f"\n== {title}: F1 {b['F']:.3f}  (nut GT {b['n_ref']}, wykrytych {b['n_est']})")
    print(f"{'przyczyna':18s} {'zgubione':>9s} {'nadmiar.':>9s} {'zysk F1':>8s}  opis")
    for c, v in sorted(b["cats"].items(), key=lambda kv: -kv[1]["gain"]):
        if v["fn"] or v["fp"]:
            print(f"{c:18s} {v['fn']:9d} {v['fp']:9d} {v['gain']:+8.3f}  {CATEGORIES[c]}")


def threshold_sweep(contexts, sliders=(0, 10, 20, 30, 40, 50, 60, 70, 80, 100, 127)):
    out = {}
    for s in sliders:
        fs = []
        for ctx in contexts:
            res = tr.finish(tr.with_slider(ctx["analysis"], s))
            fs.append(ev.note_scores(ctx["truth"]["notes"], res.notes)[2])
        out[s] = float(np.mean(fs))
    return out


def auc(scores, labels):
    """P(losowa dobra nuta ma wyższy wynik niż losowa błędna) — Mann–Whitney."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    if labels.all() or not labels.any():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores):  # remisy: średnia ranga
        m = scores == v
        ranks[m] = ranks[m].mean()
    pos = labels.sum()
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * (~labels).sum()))


def confidence_report(contexts):
    feats = defaultdict(list)
    ok = []
    for ctx in contexts:
        est = ev.pitched(ctx["result"].notes)
        good = {j for _, j in ev.match_pairs(ctx["truth"]["notes"], est, ONSET_TOL)}
        for j, n in enumerate(est):
            ok.append(j in good)
            feats["pewność"].append(n["confidence"])
            feats["długość [beaty]"].append(n["beats"])
            feats["głośność"].append(n["velocity"])
    ok = np.array(ok)
    conf = np.array(feats["pewność"])
    qs = np.quantile(conf, [0, .2, .4, .6, .8, 1])
    buckets = []
    for a, b in zip(qs, qs[1:]):
        m = (conf >= a) & (conf <= b)
        buckets.append((float(a), float(b), float(ok[m].mean()) if m.any() else float("nan"), int(m.sum())))
    return {"auc": {k: auc(v, ok) for k, v in feats.items()}, "precision_by_confidence": buckets,
            "share_correct": float(ok.mean())}


def fingering_report(contexts):
    """Palcowanie z aplikacji (Viterbi) na nutach GT kontra struna/próg od człowieka."""
    same = total = same_pos = 0
    per_track = []
    for ctx in contexts:
        if not ctx["truth"]["notes"] or "string" not in ctx["truth"]["notes"][0]:
            continue
        # flażolety gra się gdzie indziej niż zwykłe nuty tej wysokości — poza oceną
        ref = [n for n in ctx["truth"]["notes"] if n.get("style") != "HA"]
        got = notation.fingering([n["pitch"] for n in ref], ctx["truth"]["tuning_midi"])
        s_ok = [g is not None and g[0] == n["string"] and g[1] == n["fret"] for g, n in zip(got, ref)]
        # „pozycja” = ten sam próg ±2 (ręka w tym samym miejscu gryfu, inna struna dopuszczalna)
        p_ok = [g is not None and abs(g[1] - n["fret"]) <= 2 for g, n in zip(got, ref)]
        same += sum(s_ok)
        same_pos += sum(p_ok)
        total += len(ref)
        per_track.append((ctx["name"], float(np.mean(s_ok)), float(np.mean(p_ok)), len(ref)))
    return {"exact": same / total if total else float("nan"),
            "position": same_pos / total if total else float("nan"), "tracks": per_track}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(ev.DATASETS), required=True)
    ap.add_argument("--engine", choices=list(tr.ENGINES), default=tr.DEFAULT_ENGINE)
    ap.add_argument("--separation", choices=["demucs", "oracle"])
    ap.add_argument("--demucs-model", default="bs_roformer_sw")
    ap.add_argument("--crop", type=float, nargs=2, default=[30, 90])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    contexts = []
    for spec in list(ev.DATASETS[args.dataset]())[:args.limit]:
        ctx = ev.run_track(*spec, args.engine, args.separation, tuple(args.crop), False, args.demucs_model)
        contexts.append(ctx)
        print(f"  {ctx['name']}: {len(ctx['result'].notes)} nut", file=sys.stderr)
    mode = contexts[0]["mode"] if contexts else "?"
    title = f"{args.dataset} / {args.demucs_model if mode == 'demucs' else mode}"

    report = {"title": title, "breakdown": breakdown(contexts)}
    print_breakdown(title, report["breakdown"])

    report["sweep"] = threshold_sweep(contexts)
    print("\nPróg pewności (suwak -> średnie F1): " +
          "  ".join(f"{s}: {f:.3f}" for s, f in report["sweep"].items()))

    report["confidence"] = confidence_report(contexts)
    c = report["confidence"]
    print(f"\nCzy cecha nuty przewiduje, że jest dobra (AUC; 0.5 = nie, 1 = idealnie), trafnych {c['share_correct']:.0%}:")
    for k, v in c["auc"].items():
        print(f"  {k:16s} {v:.3f}")
    print("  trafność według pewności (kwintyle): " +
          "  ".join(f"{a:.2f}–{b:.2f}: {p:.0%}" for a, b, p, _ in c["precision_by_confidence"]))

    fing = fingering_report(contexts)
    if fing["tracks"]:
        report["fingering"] = fing
        print(f"\nPalcowanie na nutach GT: struna+próg jak u człowieka {fing['exact']:.0%}, "
              f"ta sama pozycja ręki (±2 progi) {fing['position']:.0%}")
        for name, a, b, n in fing["tracks"]:
            print(f"  {name[:40]:40s} {a:5.0%} {b:5.0%}  ({n} nut)")

    if args.json:
        args.json.write_text(json.dumps(report, indent=1, default=float, ensure_ascii=False))


if __name__ == "__main__":
    main()
