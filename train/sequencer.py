"""Losowe, ale muzyczne linie basu: style, tempa, swing, techniki, stroje, niedokładności wykonania."""
from dataclasses import dataclass

import numpy as np

# techniki — etykiety modelu
NORMAL, SLAP, POP, DEAD, LEGATO, SLIDE, HARMONIC = range(7)
TECHS = ["normal", "slap", "pop", "dead", "legato", "slide", "harmonic"]

TUNINGS = [([28, 33, 38, 43], 0.55), ([26, 33, 38, 43], 0.08), ([23, 28, 33, 38, 43], 0.22),
           ([27, 32, 37, 42], 0.07), ([26, 31, 36, 41], 0.04), ([24, 31, 36, 41], 0.04)]
SCALES = {"m": [0, 3, 5, 7, 10, 12, 2, 8, 14], "M": [0, 4, 7, 9, 12, 2, 5, 11, 14], "7": [0, 4, 7, 10, 12, 9, 2, 5, 14]}
PROGRESSIONS = [[(0, "m"), (5, "m"), (3, "M"), (10, "M")], [(0, "M"), (7, "M"), (9, "m"), (5, "M")],
                [(0, "7"), (5, "7"), (0, "7"), (7, "7")], [(2, "m"), (7, "7"), (0, "M"), (9, "m")],
                [(0, "m"), (10, "M"), (8, "M"), (7, "7")], [(0, "m")], [(0, "7")], [(0, "m"), (3, "M")],
                [(0, "M"), (5, "M")], [(9, "m"), (5, "M"), (0, "M"), (7, "M")]]


@dataclass
class Note:
    beat: float
    beats: float
    pitch: int
    vel: float = 0.8
    tech: int = NORMAL
    string: int = 0
    fret: int = 0
    start: float = 0.0
    end: float = 0.0
    palm: bool = False
    glide: float = 0.0     # s — czas ślizgu
    node: float = 0.0      # flażolet: miejsce dotknięcia (ułamek struny od siodełka)


def pick_tone(rng, root, quality, spread=1):
    s = SCALES[quality]
    p = 1 / (1 + np.arange(len(s))) ** 0.8
    return root + s[rng.choice(len(s), p=p / p.sum())]


def bar_pattern(rng, style, bpb, root, quality, prev):
    """Lista (pozycja, długość, wysokość, głośność, technika) w obrębie taktu."""
    out = []
    add = lambda b, d, p, v=0.8, t=NORMAL: out.append((b, d, p, v, t)) if b < bpb - 1e-6 else None
    n8, n16 = bpb * 2, bpb * 4
    tone = lambda: pick_tone(rng, root, quality)
    if style == "eighths":
        p = root
        for i in range(n8):
            if rng.random() < 0.15:
                p = tone()
            elif rng.random() < 0.3:
                p = root
            if rng.random() > 0.05:
                add(i / 2, 0.5, p, 0.9 if i % 2 == 0 else 0.75)
    elif style == "sixteenths":
        p = root
        for i in range(n16):
            if i % 4 == 0 and rng.random() < 0.4:
                p = tone()
            if rng.random() > 0.08:
                add(i / 4, 0.25, p, 0.9 if i % 4 == 0 else rng.uniform(0.55, 0.8))
    elif style == "gallop":
        for b in range(bpb):
            p = root if rng.random() < 0.75 else tone()
            for o, d in ((0, .5), (.5, .25), (.75, .25)):
                add(b + o, d, p)
    elif style == "funk":
        for i in range(n16):
            r = rng.random()
            strong = i % 4 == 0
            if i == 0 or r < (0.55 if strong else 0.38):
                add(i / 4, rng.choice([.25, .25, .5]), root if i == 0 or rng.random() < .35 else tone(), rng.uniform(.6, 1))
            elif r < 0.55:
                add(i / 4, .25, root, rng.uniform(.3, .6), DEAD)
    elif style == "slap":
        for i in range(n16):
            r = rng.random()
            if i == 0 or (i % 4 == 0 and r < .6) or r < .22:
                add(i / 4, rng.choice([.25, .5]), root if rng.random() < .75 else tone(), rng.uniform(.7, 1), SLAP)
            elif r < .42:
                add(i / 4, .25, root + 12 if rng.random() < .7 else tone() + 12, rng.uniform(.7, 1), POP)
            elif r < .55:
                add(i / 4, .25, root, rng.uniform(.4, .8), DEAD)
            elif r < .62:
                add(i / 4, .25, tone(), .7, LEGATO)
    elif style == "walking":
        p = root
        for b in range(bpb):
            if b:
                p = p + int(rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])) if rng.random() < .75 else tone()
            if rng.random() < .15:
                add(b, .5, p)
                add(b + (.5 if rng.random() < .5 else 2 / 3), .33, p if rng.random() < .5 else tone(), .6,
                    DEAD if rng.random() < .25 else NORMAL)
            else:
                add(b, 1, p)
    elif style == "ballad":
        b = 0
        while b < bpb:
            d = float(rng.choice([1, 1.5, 2, 2, 3, 4]))
            add(b, min(d, bpb - b), root if b == 0 else tone())
            b += d
    elif style == "disco":
        for i in range(n8):
            add(i / 2, .5, root + (12 if i % 2 else 0), .9 if i % 2 == 0 else .75, POP if False else NORMAL)
    elif style == "reggae":
        for b, d in ((0, .5), (.75, .25), (1.5, .5), (2, .5), (2.75, .5), (3.5, .5)):
            if rng.random() < .7:
                add(b, d, root if rng.random() < .5 else tone())
    elif style == "shuffle":
        for b in range(bpb):
            p = root if rng.random() < .5 else tone()
            add(b, 2 / 3, p)
            if rng.random() < .75:
                add(b + 2 / 3, 1 / 3, p if rng.random() < .6 else tone(), .7)
    elif style == "triplets":
        for i in range(bpb * 3):
            if rng.random() < .8:
                add(i / 3, 1 / 3, tone() if i % 3 == 0 or rng.random() < .3 else (out[-1][2] if out else root))
    elif style == "latin":
        for b, d in ((0, 1), (1.5, 1), (2.5, .5), (3, 1), (3.5, .5)):
            if rng.random() < .8:
                add(b, d, root if rng.random() < .4 else tone())
    else:  # "melodic"
        b = 0
        while b < bpb:
            d = float(rng.choice([.25, .25, .5, .5, .5, .75, 1, 1.5]))
            if rng.random() > .12:
                add(b, min(d, bpb - b), tone() + (12 if rng.random() < .25 else 0))
            b += d
    return out


HARMONICS = [(12, 12, 1 / 2), (19, 7, 1 / 3), (24, 5, 1 / 4)]   # (półtony nad pustą struną, próg, węzeł)

STYLES = {"eighths": .13, "sixteenths": .07, "gallop": .04, "funk": .15, "slap": .13, "walking": .11, "ballad": .07,
          "disco": .05, "reggae": .04, "shuffle": .06, "triplets": .03, "latin": .04, "melodic": .08}


def fingering(notes, tuning, rng):
    """Proste palcowanie: pozycja ręki wędruje powoli, puste struny gdy wypadną."""
    pos = int(rng.integers(0, 6))
    for n in notes:
        if n.tech == HARMONIC:
            continue
        best = None
        for s, o in enumerate(tuning):
            f = n.pitch - o
            if 0 <= f <= 19:
                cost = (0.5 if f == 0 else abs(f - pos - 1.5)) + 0.1 * f + rng.uniform(0, .8)
                if n.tech == POP and s < len(tuning) - 2:
                    cost += 6
                if n.tech == SLAP and s > len(tuning) - 3:
                    cost += 4
                if best is None or cost < best[0]:
                    best = (cost, s, f)
        n.string, n.fret = best[1], best[2]
        if n.fret:
            pos = int(np.clip(pos, n.fret - 4, n.fret))


def make_line(rng, seconds=32.0, styles=None):
    """-> (nuty, info). Czasy w sekundach, z ludzkimi odchyłkami. `styles` zawęża losowanie stylu."""
    names = list(styles or STYLES)
    style = rng.choice(names, p=np.array([STYLES[n] for n in names]) / sum(STYLES[n] for n in names))
    tuning = TUNINGS[rng.choice(len(TUNINGS), p=[w for _, w in TUNINGS])][0]
    lo_bpm, hi_bpm = {"sixteenths": (70, 135), "funk": (75, 125), "slap": (75, 125), "walking": (90, 240),
                      "ballad": (55, 100), "gallop": (90, 170), "melodic": (65, 140)}.get(style, (75, 180))
    bpm = rng.uniform(lo_bpm, hi_bpm)
    bpb = 3 if rng.random() < .1 and style not in ("latin", "reggae") else 4
    drift = rng.uniform(-.04, .04) if rng.random() < .3 else 0.0
    swing = rng.uniform(.54, .68) if style in ("walking", "funk", "melodic") and rng.random() < .4 else .5
    n_bars = max(2, int(seconds * bpm / 60 / bpb))
    key = int(rng.integers(0, 12))
    prog = PROGRESSIONS[rng.integers(len(PROGRESSIONS))]
    beats = np.cumsum(np.concatenate([[rng.uniform(.1, 1.0)], 60 / bpm * (1 + drift * np.linspace(0, 1, n_bars * bpb + 2))]))
    low = tuning[0]
    notes, chords, prev = [], [], None
    fixed = None
    for bar in range(n_bars):
        off, q = prog[(bar // int(rng.choice([1, 1, 2]))) % len(prog)] if bar else prog[0]
        root = low + (key + off - low) % 12
        if root + 7 < low + 12 and rng.random() < .25:
            root += 12
        chords.append((bar, root, q))
        pat = bar_pattern(rng, style, bpb, root, q, prev)
        if fixed is not None and rng.random() < .55:       # riff powtarzany z transpozycją
            pat = [(b, d, p - fixed[1] + root, v, t) for b, d, p, v, t in fixed[0]]
        else:
            fixed = (pat, root)
        if rng.random() < .06:
            pat = pat[:len(pat) // 2]
        for b, d, p, v, t in pat:
            while p < low:
                p += 12
            while p > tuning[-1] + 19 or p > 67:
                p -= 12
            notes.append(Note(bar * bpb + b, d, int(p), float(v), int(t)))
    # legato, slide i flażolety wplecione w zwykłe style
    legato_rate, slide_rate = rng.choice([0, .04, .12, .25]), rng.choice([0, .02, .08])
    harm_rate = rng.choice([.1, .3, .7]) if rng.random() < .09 and style not in ("slap", "sixteenths") else 0
    for a, b in zip(notes, notes[1:]):
        gap = b.beat - a.beat - a.beats
        close = 0 < abs(b.pitch - a.pitch) <= 4 and gap < .1 and a.tech != DEAD
        if b.tech == LEGATO and not close:
            b.tech = NORMAL
        if b.tech == NORMAL and close and a.tech != HARMONIC:
            if rng.random() < legato_rate:
                b.tech = LEGATO
            elif rng.random() < slide_rate:
                b.tech = SLIDE
        if b.tech == NORMAL and rng.random() < harm_rate:
            b.tech = HARMONIC
    for n in notes:
        if n.tech == HARMONIC:
            n.string = int(rng.integers(0, len(tuning)))
            up, n.fret, n.node = HARMONICS[rng.choice(3, p=[.45, .3, .25])]
            n.pitch = tuning[n.string] + up
    if notes and notes[0].tech in (LEGATO, SLIDE):
        notes[0].tech = NORMAL
    fingering(notes, tuning, rng)
    for a, b in zip(notes, notes[1:]):       # legato i slide tylko na tej samej strunie
        if b.tech in (LEGATO, SLIDE) and a.tech == HARMONIC:
            b.tech = NORMAL
        if b.tech in (LEGATO, SLIDE):
            f = b.pitch - tuning[a.string]
            if 0 <= f <= 20 and (b.tech == LEGATO or (f > 0 and a.fret > 0)):
                b.string, b.fret = a.string, f
            else:
                b.tech = NORMAL
    # wykonanie
    jitter, lay = rng.choice([.003, .008, .014]), rng.normal(0, .008)
    hold = rng.choice([.35, .6, .85, .97, 1.0], p=[.08, .17, .3, .25, .2])
    palm = rng.random() < .12
    idx = np.arange(len(beats))

    def when(b):
        k, f = divmod(b, 1)
        if swing != .5:
            f = f * 2 * swing if f <= .5 else swing + (f - .5) * 2 * (1 - swing)
        return float(np.interp(k + f, idx, beats))
    for n in notes:
        n.start = max(.02, when(n.beat) + lay + rng.normal(0, jitter))
        n.end = when(n.beat + n.beats * (min(hold, .5) if n.tech == DEAD else hold * rng.uniform(.9, 1.0)))
        n.palm = palm
        n.vel = float(np.clip(n.vel * rng.uniform(.8, 1.15), .25, 1.1))
    out = []
    for n in notes:
        if out and n.start - out[-1].start < .045:
            continue
        if out:
            out[-1].end = min(out[-1].end, n.start - .002)
        out.append(n)
    for a, b in zip(out, out[1:]):
        if b.tech in (LEGATO, SLIDE):
            if b.start - a.end > .2 or b.string != a.string:
                b.tech = NORMAL
            else:
                a.end = b.start
                if b.tech == SLIDE:
                    b.glide = float(min(rng.uniform(.03, .14), .6 * (b.start - a.start)))
        a.end = max(a.end, a.start + .03)
    info = {"style": str(style), "tuning": list(tuning), "bpm": float(bpm), "bpb": bpb,
            "beats": beats[:n_bars * bpb + 1].tolist(), "chords": chords, "swing": float(swing)}
    return out, info
