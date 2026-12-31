"""Dźwięk dla sequencer.py: struna fizyczna, próbki CC0 albo soundfont GM (MIT), do tego podkład GM.

    python train/synth.py --out train/data/synth --songs 2000 --seed 1

Każdy utwór: <id>.npz z polami bass, back (int16, 16 kHz), notes [początek, koniec, wysokość, technika,
struna, próg], beats, bpb. Źródła i licencje: train/README.md.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from numba import njit
from scipy.signal import butter, lfilter, resample_poly, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sequencer as seq  # noqa: E402
import string_model as sm  # noqa: E402
from sequencer import DEAD, HARMONIC, LEGATO, NORMAL, POP, SLAP, SLIDE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "eval" / "data" / "samples"
SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR = sm.SR
OUT_SR = 16000

LIBS = {   # nazwa -> mapa SFZ
    "growly": "karoryfer.growlybass/growlybass_clean.sfz",
    "growly_stac": "karoryfer.growlybass/growlybass_vicious.sfz",
    "linguine": "karoryfer.pastabass/linguine.sfz",
    "fetuccine": "karoryfer.pastabass/fetuccine.sfz",
    "spaghetti": "karoryfer.pastabass/spaghetti.sfz",
    "meat_pizz": "karoryfer.meatbass/Samples/pizz/*.wav",
    "smolken_pizz": "sfzinstruments-dsmolken-double-bass/pizz/pizz_*.ogg",
    "finger_yr": "electric-bass-YR/FingerBassYR 20190930.sfz",
    "pick_yr": "electric-bass-YR/PickedBassYR 20190930.sfz",
    "synth1": "synth-bass-1/SynthBass1 20190723.sfz",
    "synth2": "synth-bass-2/SynthBass2 20210405.sfz",
    "pbf": "PBF/PBF/*.sfz",
    "fashion": "karoryfer.fashionbass/fashionbass_clean.sfz",   # tylko zestaw testowy
}
HELD_OUT_LIBS = {"fashion"}
HELD_OUT_GM = {37}


# ── biblioteki próbek ────────────────────────────
def parse_sfz(path: Path):
    text = path.read_text(errors="ignore")
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    scope, regions, default = {"global": {}, "master": {}, "group": {}}, [], ""
    for head, body in re.findall(r"<(\w+)>([^<]*)", text):
        ops = {}
        for m in re.finditer(r"(\w+)=(.*?)(?=\s+\w+=|\n|$)", body):
            ops[m.group(1)] = m.group(2).strip()
        if head == "control":
            default = ops.get("default_path", default)
        elif head in scope:
            scope[head] = ops
            for lower in {"global": ("master", "group"), "master": ("group",), "group": ()}[head]:
                scope[lower] = {}
        elif head == "region":
            r = {**scope["global"], **scope["master"], **scope["group"], **ops}
            if "sample" in r:
                regions.append((path.parent / (default + r["sample"]).replace("\\", "/"), r))
    return regions


def note_number(v):
    try:
        return int(v)
    except ValueError:
        m = re.match(r"([a-gA-G])([#b]?)(-?\d)", v)
        return {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[m[1].lower()] + \
            {"#": 1, "b": -1, "": 0}[m[2]] + 12 * (int(m[3]) + 1)


@lru_cache(None)
def library(name):
    """-> [(wysokość, plik)]. Wysokość z mapy SFZ, sprawdzona pomiarem f0 w check_libraries()."""
    paths = sorted(SAMPLES.glob(LIBS[name]))
    if paths[0].suffix != ".sfz":            # wysokość z nazwy pliku, np. pizz_a2_fa.ogg
        found = [(re.search(r"(?:^|_)([a-g][b#]?\d)_", f.stem + "_"), f) for f in paths]
        return sorted((note_number(m[1]) + LIB_SHIFT.get(name, 0), str(f)) for m, f in found if m)
    path = paths[0]
    out = set()
    for f, r in parse_sfz(path):
        key = r.get("pitch_keycenter", r.get("key"))
        if key is None or not f.exists() or r.get("trigger") == "release":
            continue
        k = note_number(key)
        k += LIB_SHIFT.get(name, 0)
        if LIB_LOWEST.get(name, 12) <= k <= 72 and "noise" not in str(f) and "rel" not in f.name:
            out.add((k, str(f)))
    return sorted(out)


# Karoryfer i SynthBass2 mapują próbki oktawę wyżej, niż brzmią (jak w nutach) — zmierzone f0
LIB_SHIFT = {k: -12 for k in ("growly", "growly_stac", "linguine", "fetuccine", "spaghetti", "synth2")}

# najniższe próbki tych bibliotek to przestrojone, luźne struny: brzmią 0,3–1,5 półtonu za wysoko
LIB_LOWEST = {"fashion": 29, "growly_stac": 28}


@lru_cache(400)
def load_sample(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)[:sr * 5]
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    on = np.flatnonzero(np.abs(y) > 0.05 * np.max(np.abs(y)) + 1e-9)
    y = y[max(0, on[0] - int(.004 * SR)):] if len(on) else y      # próbki z ciszą na początku
    return (y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)


def render_samples(notes, name, n, rng):
    lib = library(name)
    pitches = np.array([p for p, _ in lib])
    out = np.zeros(n)
    prev = None
    for i, x in enumerate(notes):
        d = np.abs(pitches - x.pitch) + rng.uniform(0, 1.2, len(pitches))
        p, f = lib[int(np.argmin(d))]
        y = load_sample(f)
        dur = int((x.end - x.start) * SR)
        ratio = np.full(dur + int(.05 * SR), 2.0 ** ((x.pitch - p) / 12))
        lead = 0
        if x.tech == SLIDE and prev is not None:      # ślizg: ta sama próbka z płynną zmianą wysokości
            lead = int(x.glide * SR)
            bend = np.linspace(prev.pitch - x.pitch, 0, lead)
            ratio = np.concatenate([2.0 ** ((x.pitch + np.round(bend) - p) / 12), ratio])
        pos = np.cumsum(ratio) - ratio[0]
        if x.tech in (LEGATO, SLIDE):
            pos += .06 * SR                            # bez ataku kostki / palca
        pos = pos[pos < len(y) - 1]
        y = np.interp(pos, np.arange(len(y)), y)
        rel = min(len(y), int(rng.uniform(.008, .05) * SR))
        y[-rel:] *= np.linspace(1, 0, rel)
        if x.tech in (LEGATO, SLIDE):
            y[:int(.004 * SR)] *= np.linspace(0, 1, min(len(y), int(.004 * SR)))[:len(y[:int(.004 * SR)])]
            y *= .75
        if x.tech == DEAD:
            m = min(len(y), int(rng.uniform(.03, .12) * SR))      # od suchego stuku po stuk z resztką wysokości
            y = y[:m] * np.exp(-np.arange(m) / (rng.uniform(.006, .035) * SR))
            y = y + rng.uniform(.03, .25) * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (rng.uniform(.002, .008) * SR))
        if x.palm:
            y = lfilter([.12], [1, -.88], y) * np.exp(-np.arange(len(y)) / (.12 * SR)) * 1.5
        a = int(x.start * SR) - lead
        if lead and a > 0:
            fade = min(a, int(.01 * SR))
            out[a:a + len(y)] *= 0
        e = min(n, a + len(y))
        out[a:e] += x.vel * y[:e - a]
        prev = x
    return out


# ── struna fizyczna ──────────────────────────────
def render_string(notes, tuning, n, rng):
    out = np.zeros(n)
    bright = rng.uniform(.7, 4)
    kind = sm.PICK if rng.random() < .3 else sm.PLUCK
    pos0 = rng.uniform(.68, .92)
    width = 1 if kind == sm.PICK else int(rng.integers(1, 6))
    detune = 2 ** (rng.normal(0, .05) / 12)
    per = {}
    for x in notes:
        t, off = int(x.start * SR), int(x.end * SR)
        e = dict(t=t, off=off, kind=kind, fret=x.fret, pos=pos0 + rng.normal(0, .02), amp=1.6 * x.vel, width=width,
                 damp=rng.uniform(.004, .03) if x.palm else 0, touch=0)
        if x.tech == SLAP:
            e.update(kind=sm.SLAP, amp=.16 * x.vel, width=int(rng.integers(2, 5)), pos=rng.uniform(.5, .68), damp=0)
        elif x.tech == POP:
            e.update(kind=sm.POP, amp=2.6 * x.vel, width=int(rng.integers(1, 3)), pos=rng.uniform(.55, .75), damp=0)
        elif x.tech == DEAD:
            slappy = rng.random() < .5
            e.update(kind=sm.DEAD, amp=(.12 if slappy else .05) * x.vel, width=int(rng.integers(2, 6)),
                     damp=10 ** rng.uniform(-2.7, -1), fret=max(x.fret, 2), pos=rng.uniform(.55, .85))
        elif x.tech == HARMONIC:
            e.update(fret=0, touch=x.node, pos=rng.uniform(.82, .93))
        elif x.tech == LEGATO:
            p = per.get(x.string)
            up = p and x.fret > p[-1]["fret"]
            e.update(kind=sm.HAMMER if up else sm.PULL, amp=(.05 if up else .35) * x.vel, width=2,
                     pos=.12, damp=0)
        elif x.tech == SLIDE:
            g = max(1, int(x.glide * SR))
            e.update(kind=sm.SLIDE, t=t - g, width=g, damp=0)
        per.setdefault(x.string, []).append(e)
    for s, ev in per.items():
        ev = [e for e in ev if e["t"] < n - 10]
        for a, b in zip(ev, ev[1:]):
            if b["kind"] in (sm.HAMMER, sm.PULL, sm.SLIDE):
                a["off"] = b["t"] + 1
        if ev:
            f = 440 * 2 ** ((tuning[s] - 69) / 12) * detune
            out += sm.simulate(ev, n, f, rng, bright=bright, action=rng.uniform(.7, 1.6))
    return out


# ── soundfont ────────────────────────────────────
def fluid(midi, sr, gain=.6):
    with tempfile.TemporaryDirectory() as d:
        midi.write(f"{d}/x.mid")
        subprocess.run(["fluidsynth", "-ni", "-g", str(gain), "-r", str(sr), "-F", f"{d}/x.wav", SF2, f"{d}/x.mid"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        y, _ = sf.read(f"{d}/x.wav", dtype="float32")
    return y.mean(1)


def render_gm_bass(notes, program, n, rng):
    import pretty_midi as pm
    m = pm.PrettyMIDI(resolution=960)
    inst = pm.Instrument(program)
    prev = None
    for x in notes:
        if x.tech == DEAD:
            inst.notes.append(pm.Note(int(50 * x.vel) + 20, x.pitch, x.start, x.start + .03))
            continue
        if x.tech in (LEGATO, SLIDE):
            x.tech = NORMAL
        inst.notes.append(pm.Note(int(np.clip(110 * x.vel, 30, 127)), x.pitch, x.start, x.end))
        prev = x
    m.instruments.append(inst)
    y = fluid(m, SR)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def render_backing(notes, info, n, rng):
    """Perkusja + akordy + melodia z GM; stopa często razem z basem, jak w prawdziwych utworach."""
    import pretty_midi as pm
    beats, bpb = np.array(info["beats"]), info["bpb"]
    m = pm.PrettyMIDI(resolution=960)
    idx = np.arange(len(beats))
    at = lambda b: float(np.interp(b, idx, beats))
    dr = pm.Instrument(0 if rng.random() < .7 else int(rng.choice([8, 16, 24, 25, 32, 40])), is_drum=True)
    hit = lambda p, b, v: dr.notes.append(pm.Note(int(np.clip(v, 1, 127)), p, max(0, at(b) + rng.normal(0, .004)),
                                                  max(0, at(b)) + .1))
    hat, div = int(rng.choice([42, 42, 46, 51])), int(rng.choice([1, 2, 2, 4]))
    kicks = [b for b in range(bpb * 2) if b == 0 or rng.random() < .35]
    for bar in range(len(info["chords"])):
        for k in kicks:
            hit(36, bar * bpb + k / 2, rng.uniform(85, 125))
        for b in range(1, bpb, 2):
            hit(38, bar * bpb + b, rng.uniform(80, 125))
        for i in range(bpb * div):
            hit(hat, bar * bpb + i / div, rng.uniform(40, 95))
        if bar % 8 == 0 and rng.random() < .7:
            hit(49, bar * bpb, 100)
        if rng.random() < .12:
            for i in range(4):
                hit(int(rng.choice([45, 47, 50, 38])), bar * bpb + bpb - 1 + i / 4, 95)
    if rng.random() < .92:
        m.instruments.append(dr)
    for _ in range(int(rng.integers(1, 4))):
        inst = pm.Instrument(int(rng.choice([0, 1, 4, 5, 16, 18, 24, 25, 26, 27, 28, 29, 30, 48, 50, 61, 80, 81, 88, 89])))
        rhythm = [b / 2 for b in range(bpb * 2) if b == 0 or rng.random() < rng.choice([.15, .5, .9])]
        up = 12 * int(rng.integers(2, 4))
        for bar, root, q in info["chords"]:
            iv = {"m": (0, 3, 7), "M": (0, 4, 7), "7": (0, 4, 10)}[q]
            for r0, r1 in zip(rhythm, rhythm[1:] + [bpb]):
                for i in iv:
                    p = root % 12 + 24 + up + i
                    inst.notes.append(pm.Note(int(rng.uniform(50, 100)), p, at(bar * bpb + r0), at(bar * bpb + r1) - .01))
        m.instruments.append(inst)
    if rng.random() < .5:
        inst = pm.Instrument(int(rng.choice([52, 53, 54, 56, 65, 66, 73, 80, 85, 40])))
        for bar, root, q in info["chords"]:
            b = 0.0
            while b < bpb:
                d = float(rng.choice([.5, .5, 1, 1.5, 2]))
                if rng.random() < .75:
                    inst.notes.append(pm.Note(int(rng.uniform(70, 115)), seq.pick_tone(rng, root % 12 + 60, q),
                                              at(bar * bpb + b), at(min(bpb, b + d) + bar * bpb)))
                b += d
        m.instruments.append(inst)
    y = fluid(m, OUT_SR, .5)
    k = int(n * OUT_SR / SR)
    return np.pad(y, (0, max(0, k - len(y))))[:k]


# ── brzmienie ────────────────────────────────────
@njit(cache=True)
def _compress(x, thr, ratio, att, rel):
    env = 0.0
    y = np.empty_like(x)
    for i in range(len(x)):
        a = abs(x[i])
        env += (att if a > env else rel) * (a - env)
        y[i] = x[i] * (env / thr) ** (1 / ratio - 1) if env > thr else x[i]
    return y


def peaking(x, f, gain_db, q):
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / SR
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * a, -2 * np.cos(w), 1 - al * a])
    d = np.array([1 + al / a, -2 * np.cos(w), 1 - al / a])
    return lfilter(b / d[0], d / d[0], x)


def tone(x, rng):
    x = x / (np.percentile(np.abs(x), 99.8) + 1e-9)
    x = sosfilt(butter(2, rng.uniform(1200, 7000), fs=SR, output="sos"), x)
    x = sosfilt(butter(2, rng.uniform(18, 50), "high", fs=SR, output="sos"), x)
    for lo, hi, g in ((60, 150, 6), (250, 900, 8), (900, 3500, 9)):
        x = peaking(x, rng.uniform(lo, hi), rng.normal(0, g / 2), rng.uniform(.5, 1.5))
    x = x / (np.percentile(np.abs(x), 99.8) + 1e-9)
    if rng.random() < .75:
        x = _compress(x, rng.uniform(.08, .5), rng.uniform(1.5, 8), 1 - np.exp(-1 / (rng.uniform(.002, .02) * SR)),
                      1 - np.exp(-1 / (rng.uniform(.05, .25) * SR)))
    if rng.random() < .3:
        g = 10 ** (rng.uniform(0, 28) / 20)
        d = np.tanh(g * x + rng.uniform(0, .3)) / np.tanh(g)
        d = sosfilt(butter(2, rng.uniform(1500, 5000), fs=SR, output="sos"), d - d.mean())
        x = d * (w := rng.uniform(.3, 1)) + x * (1 - w)
    if rng.random() < .07:                                       # chorus
        t = np.arange(len(x))
        dl = SR * (.012 + .004 * np.sin(2 * np.pi * rng.uniform(.2, 1.5) * t / SR))
        x = x + .7 * np.interp(t - dl, t, x)
    if rng.random() < .2:                                        # pogłos
        k = int(rng.uniform(.1, .6) * SR)
        ir = rng.normal(0, 1, k) * np.exp(-6 * np.arange(k) / k)
        ir /= np.sqrt(np.sum(ir ** 2))
        from scipy.signal import fftconvolve
        x = x + rng.uniform(.03, .2) * fftconvolve(x, ir)[:len(x)]
    return x / (np.max(np.abs(x)) + 1e-9)


def make_song(seed, seconds=32.0, held_out=False, styles=None):
    rng = np.random.default_rng(seed)
    notes, info = seq.make_line(rng, seconds, styles)
    if len(notes) < 4:
        return make_song(seed + 10_000_019, seconds, held_out, styles)
    total = notes[-1].end + 1.0
    n = int(total * SR)
    slappy = info["style"] == "slap"
    r = rng.random()
    if held_out:
        source = "string" if r < .4 else "lib:fashion" if r < .7 else "gm:37" if slappy else "lib:fashion"
    elif r < (.75 if slappy else .42):
        source = "string"
    elif r < .8 and not slappy:
        source = "lib:" + str(rng.choice(sorted(set(LIBS) - HELD_OUT_LIBS)))
    else:
        progs = [36, 36, 36] if slappy else [32, 33, 34, 35, 36, 38, 39, 43 if rng.random() < .3 else 33]
        source = f"gm:{rng.choice(progs)}"
    if source != "string":
        for x in notes:                    # bez fizyki struny slap/pop to zwykłe próbki
            if x.tech == HARMONIC or (source.startswith("lib") and x.tech in (SLAP, POP)):
                x.tech = NORMAL
    if source == "string":
        y = render_string(notes, info["tuning"], n, rng)
    elif source.startswith("lib"):
        y = render_samples(notes, source[4:], n, rng)
    else:
        y = render_gm_bass(notes, int(source[3:]), n, rng)
    y = resample_poly(tone(y, rng), OUT_SR, SR)
    back = render_backing(notes, info, n, rng)
    k = min(len(y), len(back))
    y, back = y[:k], back[:k]
    arr = []
    for x in notes:
        tech = x.tech if source == "string" or x.tech in (DEAD, LEGATO, SLIDE) else -1
        if source.startswith("lib") and x.tech == NORMAL:
            tech = NORMAL
        arr.append([x.start, x.end, x.pitch, tech, x.string, x.fret])
    info.update(source=source, seed=int(seed))
    q = lambda a: np.clip(a / (np.max(np.abs(a)) + 1e-9) * 30000, -32768, 32767).astype(np.int16)
    return dict(bass=q(y), back=q(back), notes=np.array(arr, np.float32), info=info)


def _job(a):
    seed, out, held, styles = a
    f = Path(out) / f"{seed:07d}.npz"
    if f.exists():
        return 0
    try:
        s = make_song(seed, held_out=held, styles=styles)
    except Exception as e:
        print("błąd", seed, repr(e), flush=True)
        return 0
    np.savez(f, bass=s["bass"], back=s["back"], notes=s["notes"], info=json.dumps(s["info"], default=float))
    return len(s["bass"]) / OUT_SR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--songs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--held-out", action="store_true", help="biblioteki spoza zbioru uczącego")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--styles", help="np. funk,slap — tylko te style")
    a = ap.parse_args()
    styles = a.styles.split(",") if a.styles else None
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs) as p:
        done = sum(p.imap_unordered(_job, [(a.seed * 100000 + i, a.out, a.held_out, styles) for i in range(a.songs)]))
    print(f"{done / 3600:.2f} h dźwięku")


if __name__ == "__main__":
    main()
