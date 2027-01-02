"""Zapis wyniku: tabulatura ASCII (z palcowaniem całej frazy), MIDI i MusicXML.

Wszystkie formaty biorą pozycje nut z siatki beatów (`beat`, `beats` w ćwierćnutach
od „raz” taktu 1), więc kreski taktowe zgadzają się z utworem nawet przy zmiennym tempie.
"""
import base64
import io
import math
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

from .rhythm import SUBDIVISIONS, BeatGrid

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
LETTERS = "CDEFGAB"
# Puste struny od najgrubszej: E1 A1 D2 G2, w 5-strunowym dochodzi B0
STANDARD_OPEN = {4: [28, 33, 38, 43], 5: [23, 28, 33, 38, 43]}
# Stroje odniesienia. Strój obniżony o 1–4 półtony w całości zapisuje się w nutach jak
# odniesienie (konwencja wydawnictw basowych: nuta na pięciolinii = to samo miejsce na gryfie)
REFERENCE_TUNINGS = {"standard": [28, 33, 38, 43], "drop_d": [26, 33, 38, 43],
                     "standard5": [23, 28, 33, 38, 43], "high_c5": [28, 33, 38, 43, 48]}
MAX_TUNE_DOWN = 4
MAX_FRET = 20
LETTER_PC = [0, 2, 4, 5, 7, 9, 11]  # C D E F G A H
QUANT_LABELS = {"8": "1/8", "8t": "1/8T", "16": "1/16", "16t": "1/16T", "mixed": "1/16 + 1/8T"}


# ────────────────────────────────────────────────
# Strój i palcowanie
# ────────────────────────────────────────────────
def parse_note(name: str) -> Optional[Tuple[int, int]]:
    """Nazwa nuty -> (litera 0=C..6=B, alteracja). Przyjmuje E, Eb, E♭, F#, F♯, a także H
    (= B) oraz polskie es/is (Es, As, Fis). B to B (H), nie B-moll po polsku."""
    s = name.strip().replace("♭", "b").replace("♯", "#").upper()
    if s[:1] == "H":
        s = "B" + s[1:]
    if not s or s[0] not in LETTERS:
        return None
    alter = {"": 0, "#": 1, "B": -1, "IS": 1, "ES": -1, "S": -1}.get(s[1:])
    return None if alter is None else (LETTERS.index(s[0]), alter)


def note_display(name: str) -> str:
    """Nazwa nuty do wyświetlenia: Eb, F#, E."""
    letter, alter = parse_note(name) or (2, 0)
    return LETTERS[letter] + {0: "", 1: "#", -1: "b"}[alter]


def tuning_to_midi(tuning_list: List[str]) -> List[int]:
    """Nazwy strun (od najgrubszej; 4 albo 5) -> MIDI pustych strun. Oktawa najbliższa
    standardowi, więc drop D daje D1, a B-E-A-D daje B0."""
    ref = STANDARD_OPEN[5 if len(tuning_list) == 5 else 4]
    out = []
    for i, name in enumerate(tuning_list[:len(ref)]):
        letter, alter = parse_note(name) or (None, 0)
        pc = ref[i] % 12 if letter is None else (LETTER_PC[letter] + alter) % 12
        out.append(min((12 * o + pc for o in range(6)), key=lambda m: (abs(m - ref[i]), m)))
    return out


def tuning_info(tuning_list: List[str]) -> Dict:
    """Nazwy i MIDI pustych strun oraz `transpose`: o ile półtonów strój jest obniżony
    względem stroju odniesienia `base` (standard, drop_d, standard5, high_c5). Nuty
    zapisuje się wtedy o tyle wyżej, niż brzmią — jak w śpiewnikach basowych."""
    open_ = tuning_to_midi(tuning_list)
    base, down = None, 0
    for name, ref in REFERENCE_TUNINGS.items():
        diffs = {r - o for r, o in zip(ref, open_)} if len(ref) == len(open_) else set()
        if len(diffs) == 1 and 0 <= min(diffs) <= MAX_TUNE_DOWN:
            base, down = name, min(diffs)
            break
    return {"names": [note_display(n) for n in tuning_list[:len(open_)]], "open": open_,
            "base": base, "transpose": down}


# Palcowanie: ręka leży na progach H..H+3 (rozciągnięcie do H+4 kosztuje). Wagi sprawdzone na 17 liniach
# z palcowaniem basisty (IDMT): struna i próg jak u człowieka w 86 % nut; samo minimalizowanie ruchu między
# nutami dawało 66 %, bo pusta struna wydawała się darmowa także w środku gryfu.
HAND_SPAN, HAND_MAX = 3, 16
HARMONIC_FRETS = {12: 12, 19: 7, 24: 5}    # półtony nad pustą struną -> próg flażoletu


def fingering(pitches: List[int], open_pitches: List[int],
              techs: Optional[List[Optional[str]]] = None) -> List[Optional[Tuple[int, int]]]:
    """(struna, próg) dla każdej nuty — Viterbi po (struna, pozycja ręki) dla całej frazy. Nuty poza
    gryfem -> None. `techs`: legato i slide zostają na strunie poprzedniej nuty, flażolet
    ("harmonic") dostaje próg węzła."""
    techs = techs or [None] * len(pitches)
    hands = np.arange(1, HAND_MAX + 1)
    n_str = len(open_pitches)
    shift = np.abs(hands[:, None] - hands[None])
    move = 0.3 * shift + 0.3 * (shift > 0)
    strings = np.arange(n_str)
    cross = 0.15 * np.abs(strings[:, None] - strings[None])

    def note_cost(pitch, tech):
        cost = np.full((n_str, len(hands)), np.inf)
        frets = [None] * n_str
        for s, o in enumerate(open_pitches):
            f = pitch - o
            if tech == "harmonic" and f in HARMONIC_FRETS:
                frets[s], cost[s] = HARMONIC_FRETS[f], 0.0
            elif tech != "harmonic" and f == 0:
                frets[s], cost[s] = 0, 0.8 + 0.05 * hands + 0.5 * np.clip(hands - 2, 0, 3) / 3
            elif tech != "harmonic" and 0 < f <= MAX_FRET:
                reach = f - hands
                frets[s] = f
                cost[s] = np.where((reach >= 0) & (reach <= HAND_SPAN + 1),
                                   0.05 * hands + 0.8 * (reach == HAND_SPAN + 1), np.inf)
        return cost, frets

    result: List[Optional[Tuple[int, int]]] = [None] * len(pitches)
    total, steps = None, []
    for i, pitch in enumerate(pitches):
        cost, frets = note_cost(pitch, techs[i])
        if not np.isfinite(cost).any() and techs[i] == "harmonic":  # nie z tego stroju: zwykła nuta
            cost, frets = note_cost(pitch, None)
        if not np.isfinite(cost).any():
            continue
        js = jh = None
        if total is not None:
            stay = 6.0 * (strings[:, None] != strings[None]) if techs[i] in ("legato", "slide") else 0.0
            a = total[:, None, :] + (cross + stay)[:, :, None]      # [poprzednia struna, struna, ręka]
            js, a = a.argmin(0), a.min(0)
            b = a[:, :, None] + move[None]                          # [struna, poprzednia ręka, ręka]
            jh = b.argmin(1)
            cost = cost + b.min(1)
        total = cost
        steps.append((i, frets, js, jh))
    if not steps:
        return result
    s, h = np.unravel_index(int(np.argmin(total)), total.shape)
    for i, frets, js, jh in reversed(steps):
        result[i] = (int(s), int(frets[s]))
        if js is not None:
            h = jh[s, h]
            s = js[s, h]
    return result


# ────────────────────────────────────────────────
# Tonacja i pisownia nut (pięciolinia, MusicXML)
# ────────────────────────────────────────────────
# Profile Krumhansla–Kesslera (indeks 0 = tonika)
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
MAJOR_FIFTHS = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5]  # tonika dur (klasa wysokości) -> znaki
SHARP_ORDER = [3, 0, 4, 1, 5, 2, 6]                        # F C G D A E H; bemole odwrotnie


def estimate_key(notes: List[Dict]) -> Dict:
    """Tonacja z histogramu klas wysokości ważonego długością nut (Krumhansl–Kessler).
    Przy mniej niż 8 nutach: bez znaków przy kluczu."""
    hist = np.zeros(12)
    for n in notes:
        if n.get("tech") == "dead":
            continue
        hist[n["pitch"] % 12] += max(n.get("beats", 1.0), 0.25)
    if len(notes) < 8 or hist.std() == 0:
        return {"fifths": 0, "mode": "major", "tonic": 0}
    _, tonic, mode = max((np.corrcoef(hist, np.roll(prof, t))[0, 1], t, mode)
                         for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)) for t in range(12))
    return {"fifths": MAJOR_FIFTHS[(tonic + 3) % 12 if mode == "minor" else tonic],
            "mode": mode, "tonic": tonic}


def key_alters(fifths: int) -> List[int]:
    """Znaki przy kluczu dla liter C..H: +1 krzyżyk, -1 bemol."""
    alters = [0] * 7
    for letter in (SHARP_ORDER if fifths > 0 else SHARP_ORDER[::-1])[:abs(fifths)]:
        alters[letter] = 1 if fifths > 0 else -1
    return alters


def spell(pitch: int, key: Dict) -> Tuple[int, int, int]:
    """MIDI -> (litera 0=C..6=H, alteracja, oktawa). Dźwięki gamy jak w gamie; spoza gamy:
    białe klawisze bez znaku, czarne z krzyżykiem w tonacjach krzyżykowych (i jako
    podwyższony VII stopień w moll), w bemolowych z bemolem."""
    pc = pitch % 12
    alters = key_alters(key["fifths"])
    diatonic = [l for l in range(7) if (LETTER_PC[l] + alters[l]) % 12 == pc]
    if diatonic:
        letter, alter = diatonic[0], alters[diatonic[0]]
    elif pc in LETTER_PC:
        letter, alter = LETTER_PC.index(pc), 0
    elif key["fifths"] >= 0 or (key["mode"] == "minor" and pc == (key["tonic"] - 1) % 12):
        letter, alter = LETTER_PC.index(pc - 1), 1
    else:
        letter, alter = LETTER_PC.index((pc + 1) % 12), -1
    return letter, alter, (pitch - alter - LETTER_PC[letter]) // 12 - 1


def staff_step(pitch: int, key: Dict) -> Tuple[int, int]:
    """Bas zapisuje się oktawę wyżej, niż brzmi: (pozycja diatoniczna 7*oktawa+litera, alteracja).
    W kluczu basowym linie to 18 (G2) … 26 (A3)."""
    letter, alter, octave = spell(pitch + 12, key)
    return 7 * octave + letter, alter


def technique_mark(tech: Optional[str], fret, prev_fret) -> str:
    """Oznaczenie w tabulaturze: h / p (hammer-on, pull-off), / \\ (slide), x (martwa), * (flażolet).
    Pusty tekst = zwykła nuta. Slapu (kciuk / szarpnięcie) nie oznaczamy: na prawdziwym basie sieć myli go
    ze zwykłym szarpnięciem (eval/techniques.py)."""
    if tech in ("legato", "slide"):
        if fret is None or prev_fret is None or fret == prev_fret:
            return ""
        up = fret > prev_fret
        return ("h" if up else "p") if tech == "legato" else ("/" if up else "\\")
    return {"dead": "x", "harmonic": "*"}.get(tech, "")


LEGATO_REACH = {"legato": 4, "slide": 12}    # półtony — dalej hammer-on ani slide nie sięga


def playable_techs(notes: List[Dict]) -> List[Optional[str]]:
    """Techniki, które da się zagrać: hammer-on, pull-off i slide wychodzą z poprzedniej, jeszcze brzmiącej
    nuty innej wysokości w zasięgu ręki. Pozostałe to pomyłki rozpoznawania -> zwykła nuta."""
    out, prev = [], None
    for n in notes:
        tech = n.get("tech")
        if tech in LEGATO_REACH:
            ok = prev is not None and prev.get("tech") != "dead" and n["start"] - prev["end"] < 0.15 \
                and 0 < abs(n["pitch"] - prev["pitch"]) <= LEGATO_REACH[tech]
            tech = tech if ok else None
        out.append(tech)
        prev = n
    return out


def note_fingering(notes: List[Dict], open_pitches: List[int]):
    """Nuty z grywalną techniką i ich palcowanie: pary (nuta, pozycja)."""
    notes = [{**n, "tech": tech} for n, tech in zip(notes, playable_techs(notes))]
    return list(zip(notes, fingering([n["pitch"] for n in notes], open_pitches, [n["tech"] for n in notes])))


# ────────────────────────────────────────────────
# Tabulatura ASCII
# ────────────────────────────────────────────────
def generate_tab(notes: List[Dict], grid: BeatGrid, tuning_list: List[str],
                 quantize_mode: str = "16", tuning_cents: float = 0.0) -> str:
    if not notes:
        return "(brak wykrytych nut — spróbuj obniżyć próg pewności)"

    info = tuning_info(tuning_list)
    names, open_ = info["names"], info["open"]
    bpb = grid.beats_per_bar
    # kolumny na beat; przy mieszanym podziale beat z triolą ma 3 (6) kolumny, pozostałe 4
    subs = {int(n["beat"] + 1e-6): n["sub"] for n in notes if quantize_mode == "mixed" and "sub" in n}
    sub_of = lambda beat: subs.get(beat, SUBDIVISIONS.get(quantize_mode, 4))

    cells: Dict[Tuple[int, int], Tuple[int, object]] = {}   # (beat od początku, kolumna)
    outside, prev_fret = 0, None
    for n, pos in note_fingering(notes, open_):
        if pos:
            mark, fret = technique_mark(n.get("tech"), pos[1], prev_fret), pos[1]
            pos = (pos[0], "x" if mark == "x" else f"{fret}*" if mark == "*" else
                   f"{mark}{fret}" if mark in ("h", "p", "/", "\\") else fret)
            prev_fret = fret
        else:  # poza zakresem stroju: „?” na skrajnej strunie
            outside += 1
            pos = (0 if n["pitch"] < min(open_) else len(open_) - 1, "?")
        beat = int(n["beat"] + 1e-6)
        cells.setdefault((beat, int(round((n["beat"] - beat) * sub_of(beat)))), pos)
    n_bars = max(beat for beat, _ in cells) // bpb + 1 if cells else 1
    cw = 1 + max([2] + [len(str(p)) for _, p in cells.values()])
    bars_per_line = max(1, 100 // (SUBDIVISIONS.get(quantize_mode, 4) * bpb * cw + 1))
    width = lambda bar: cw * sum(sub_of(bar * bpb + k) for k in range(bpb))

    out = []
    for first in range(0, n_bars, bars_per_line):
        bars = range(first, min(first + bars_per_line, n_bars))
        out.append("   " + "".join(str(b + 1).ljust(width(b) + 1) for b in bars))
        for si in reversed(range(len(names))):  # najcieńsza na górze
            row = names[si].ljust(2) + "|"
            for b in bars:
                for beat in range(b * bpb, (b + 1) * bpb):
                    for c in range(sub_of(beat)):
                        pos = cells.get((beat, c))
                        row += str(pos[1]).ljust(cw, "-") if pos and pos[0] == si else "-" * cw
                row += "|"
            out.append(row)
        out.append("")

    footer = (f"Stroj: {'-'.join(names)}   BPM: {grid.bpm:.0f}   Nuty: {len(notes)}   "
              f"Siatka: {QUANT_LABELS.get(quantize_mode, '1/16')}   Metrum: {bpb}/4")
    if abs(tuning_cents) >= 10:
        footer += f"   Nagranie: {tuning_cents:+.0f} centow od A=440"
    if outside:
        footer += f"   Poza zakresem stroju (?): {outside}"
    return "\n".join(out + [footer])


# ────────────────────────────────────────────────
# Tabulatura jako dane do rysowania (renderer SVG w web_gui.html)
# ────────────────────────────────────────────────
def tab_data(notes: List[Dict], grid: BeatGrid, tuning_list: List[str],
             quantize_mode: str = "16") -> Dict:
    """Dane do rysowania tabulatury i pięciolinii oraz do odtwarzacza. Palcowanie jak w ASCII.

    Nuta: takt, pozycja (w ćwierćnutach od początku taktu), struna (0 = najwyższa), próg,
    wartość w swoim takcie (kind/dots/triplet), `tail` — ciąg dalszy w kolejnych taktach,
    `pieces` — części połączone łukami do zapisu nutowego, `staff` — pozycja na pięciolinii
    i znak chromatyczny, `pitch`/`start`/`end` — wysokość MIDI (brzmiąca) i czas w nagraniu,
    `out` — "low"/"high", gdy nuty nie da się zagrać w tym stroju (wtedy `fret` = None).
    `key` to tonacja zapisu (w stroju obniżonym przesunięta o `tuning.transpose`),
    `concert_key` — tonacja brzmiąca.
    Pauzy wypełniają luki; `beat_times` to czasy kolejnych beatów od „raz” taktu 1.
    `repeats` — powtarzające się takty (find_repeats); nuty i takty są zawsze wszystkie."""
    info = tuning_info(tuning_list)
    open_, shift = info["open"], info["transpose"]
    bpb = grid.beats_per_bar
    capacity = bpb * DIVISIONS
    # strój obniżony w całości: nuty zapisane wyżej o `shift`, tonacja też (zapis jak w śpiewnikach)
    key = estimate_key([{**n, "pitch": n["pitch"] + shift} for n in notes])
    concert_key = estimate_key(notes) if shift else key
    placed, occupied, prev_fret = [], {}, None
    for n, pos in note_fingering(notes, open_):
        # poza zakresem stroju: zostaje w nutach i odtwarzaczu, w TAB „?” na skrajnej strunie
        out = None if pos else ("low" if n["pitch"] < min(open_) else "high")
        string = len(open_) - 1 - pos[0] if pos else (len(open_) - 1 if out == "low" else 0)
        start, length = int(round(n["beat"] * DIVISIONS)), max(1, int(round(n["beats"] * DIVISIONS)))
        bar, off = divmod(start, capacity)
        dur = min(length, capacity - off)
        tail, left, b = [], length - dur, bar + 1  # nuta trzymana przez kreskę taktową
        while left > 0:
            d = min(left, capacity)
            tail.append({"bar": b, "dur": round(d / DIVISIONS, 4), **_value(d)})
            occupied.setdefault(b, []).append((0, d))
            left, b = left - d, b + 1
        placed.append({"bar": bar, "pos": round(off / DIVISIONS, 4), "dur": round(dur / DIVISIONS, 4),
                       "string": string, "fret": pos[1] if pos else None, "out": out,
                       **_value(dur), "tail": tail,
                       "pieces": [{"bar": pb, "pos": round(po / DIVISIONS, 4), **_value(pd)}
                                  for pb, po, pd in _note_pieces(start, length, capacity)],
                       "pitch": n["pitch"], "start": n["start"], "end": n["end"],
                       "mark": technique_mark(n.get("tech"), pos[1], prev_fret) if pos else ""})
        prev_fret = pos[1] if pos else None
        occupied.setdefault(bar, []).append((off, off + dur))
    n_bars = max(occupied) + 1 if occupied else 0

    # Znaki chromatyczne: obowiązują do końca taktu na tej samej pozycji; łuk ich nie powtarza
    alters, bar_state, state = key_alters(key["fifths"]), None, {}
    for n in placed:
        step, alter = staff_step(n["pitch"] + shift, key)
        if n["bar"] != bar_state:
            bar_state, state = n["bar"], {}
        n["staff"] = {"step": step, "acc": alter if alter != state.get(step, alters[step % 7]) else None}
        state[step] = alter

    rests = []
    for bar in range(n_bars):
        cursor = 0
        for start, end in sorted(occupied.get(bar, [])) + [(capacity, capacity)]:
            if start > cursor:
                rests += [{"bar": bar, "pos": round(p / DIVISIONS, 4), **_value(d)}
                          for p, d in _rest_pieces(cursor, start)]
            cursor = max(cursor, end)

    beat_times = grid.to_seconds(np.arange(n_bars * bpb + 1, dtype=float))
    return {"strings": list(reversed(info["names"])), "beats_per_bar": bpb,
            "subdivision": SUBDIVISIONS.get(quantize_mode, 4), "bars": n_bars, "bpm": grid.bpm,
            "grid": QUANT_LABELS.get(quantize_mode, "1/16"), "notes": placed, "rests": rests,
            "key": key, "concert_key": concert_key, "tuning": info,
            "out_of_range": sum(1 for n in placed if n["out"]),
            "repeats": find_repeats(_bar_contents(placed, n_bars)),
            "beat_times": [round(float(t), 4) for t in np.atleast_1d(beat_times)]}


MAX_REPEAT = 16            # taktów — najdłuższy szukany fragment
REPEAT_COST, ENDING_COST = 1.0, 0.5   # w taktach: znak repetycji musi skracać zapis, a nie tylko go komplikować


def _bar_contents(placed: List[Dict], n_bars: int) -> List[Tuple]:
    """Treść taktu do porównań: początki nut i wysokości. Długości się nie liczą, bo rozpoznawanie myli je
    najczęściej. Takt bez początku nuty jest pusty albo wypełniony nutą trzymaną z poprzedniego."""
    bars, held = [[] for _ in range(n_bars)], {}
    for n in placed:
        bars[n["bar"]].append((n["pos"], "x" if n["mark"] == "x" else n["pitch"]))
        held.update({t["bar"]: n["pitch"] for t in n["tail"]})
    return [tuple(b) or ((("held", held[i]),) if i in held else ()) for i, b in enumerate(bars)]


def find_repeats(contents: List[Tuple]) -> List[Dict]:
    """Repetycje skracające zapis najbardziej (programowanie dynamiczne od końca utworu):
      {"bar", "len", "times", "ending"} — `len` taktów od `bar` granych `times` razy; gdy `ending` > 0,
          ostatni raz ma inne zakończenie tej długości (volty: wspólna część, 1. i 2. zakończenie),
      {"bar", "rest"} — kilka pustych taktów z rzędu (pauza wielotaktowa)."""
    n = len(contents)
    cost: List[float] = [0.0] * (n + 1)
    pick: List[Optional[Dict]] = [None] * n

    def offer(i, c, item):
        if c < cost[i]:
            cost[i], pick[i] = c, item

    for i in range(n - 1, -1, -1):
        cost[i] = cost[i + 1] + 1
        if not contents[i]:
            j = next((j for j in range(i, n) if contents[j]), n)
            if j - i > 1:
                offer(i, cost[j] + 1, {"bar": i, "rest": j - i})
        for size in range(1, min(MAX_REPEAT, (n - i) // 2) + 1):
            block = contents[i:i + size]
            if not any(block):
                continue
            times = 1
            while contents[i + times * size:i + (times + 1) * size] == block:
                times += 1
                offer(i, cost[i + times * size] + size + REPEAT_COST,
                      {"bar": i, "len": size, "times": times, "ending": 0})
            end = i + (times + 1) * size
            for ending in range(1, min(2, size - 2) + 1):
                if end <= n and contents[i + times * size:end - ending] == block[:-ending]:
                    offer(i, cost[end] + size + ending + REPEAT_COST + ENDING_COST,
                          {"bar": i, "len": size, "times": times + 1, "ending": ending})
    out, i = [], 0
    while i < n:
        item = pick[i]
        if item:
            out.append(item)
        i += 1 if not item else item["rest"] if "rest" in item else item["len"] * item["times"]
    return out


def _value(divs: int) -> Dict:
    """Największa wartość rytmiczna mieszcząca się w `divs` (jak nuty w MusicXML)."""
    _, kind, dots, triplet = next(p for p in PIECES if p[0] <= divs)
    return {"kind": kind, "dots": dots, "triplet": triplet}


def _note_pieces(start: int, length: int, capacity: int):
    """Nuta [start, start+length) w podziałach -> (takt, pozycja w takcie, długość) części
    połączonych łukami: osobno w każdym takcie, a w takcie po beatach jak pauzy — chyba że
    nuta od beatu mieści się w jednej wartości (półnuta, ćwierćnuta z kropką)."""
    out, cursor, end = [], start, start + length
    while cursor < end:
        bar, off = divmod(cursor, capacity)
        seg_end = min(end - bar * capacity, capacity)
        if off % DIVISIONS == 0 and any(p[0] == seg_end - off for p in PIECES):
            parts = [(off, seg_end - off)]
        else:
            parts = _rest_pieces(off, seg_end)
        out += [(bar, o, d) for o, d in parts]
        cursor = bar * capacity + seg_end
    return out


def _rest_pieces(start: int, end: int):
    """Luka [start, end) w podziałach -> (pozycja, długość) pauz; granice ćwierćnut
    nie są przekraczane w częściach niepełnych, więc rytm czyta się po beatach."""
    out, cursor = [], start
    while cursor < end:
        next_beat = (cursor // DIVISIONS + 1) * DIVISIONS
        if cursor % DIVISIONS or end - cursor < DIVISIONS:
            chunk = min(end, next_beat) - cursor           # dopełnienie bieżącej ćwierćnuty
        else:
            chunk = (end - cursor) // DIVISIONS * DIVISIONS  # pełne ćwierćnuty razem
        for piece in _pieces(chunk):
            out.append((cursor, piece[0]))
            cursor += piece[0]
    return out


# ────────────────────────────────────────────────
# MIDI
# ────────────────────────────────────────────────
def notes_to_midi_b64(notes: List[Dict], grid: BeatGrid) -> Optional[str]:
    try:
        from midiutil import MIDIFile
    except ImportError:
        return None
    if not notes:
        return None
    bpb = grid.beats_per_bar
    midi = MIDIFile(1)
    # Mapa tempa takt po takcie — MIDI zostaje zgrane z nagraniem przy zmiennym tempie
    n_bars = int((notes[-1]["beat"] + notes[-1]["beats"]) // bpb) + 1
    prev = None
    for bar, tempo in enumerate(grid.bar_tempos(n_bars)):
        tempo = round(tempo, 1)
        if prev is None or abs(tempo - prev) >= 0.5:
            midi.addTempo(0, bar * bpb, tempo)
            prev = tempo
    midi.addTimeSignature(0, 0, bpb, 2, 24)  # mianownik jako potęga dwójki: 2 -> ćwierćnuta
    midi.addProgramChange(0, 0, 0, 33)      # Electric Bass (finger)
    for n in notes:
        dead = n.get("tech") == "dead"      # martwa nuta: krótkie, ciche stuknięcie
        midi.addNote(0, 0, n["pitch"], n["beat"], 0.05 if dead else max(n["beats"], 0.05),
                     max(1, min(127, n.get("velocity", 90) // (2 if dead else 1))))
    buf = io.BytesIO()
    midi.writeFile(buf)
    return base64.b64encode(buf.getvalue()).decode()


# ────────────────────────────────────────────────
# MusicXML
# ────────────────────────────────────────────────
DIVISIONS = 12  # na ćwierćnutę: szesnastka = 3, triola ósemkowa = 4, triola szesnastkowa = 2
# (długość, typ, kropki, triola) od najdłuższej — rozkład zachłanny z łukami
PIECES = [(48, "whole", 0, False), (36, "half", 1, False), (24, "half", 0, False),
          (18, "quarter", 1, False), (12, "quarter", 0, False), (9, "eighth", 1, False),
          (6, "eighth", 0, False), (4, "eighth", 0, True), (3, "16th", 0, False),
          (2, "16th", 0, True), (1, "32nd", 0, True)]


def _pieces(total: int):
    while total > 0:
        piece = next(p for p in PIECES if p[0] <= total)
        yield piece
        total -= piece[0]


def _add_note(measure, spelled: Optional[Tuple[int, int, int]], piece, tie_start=False, tie_stop=False,
              dead=False):
    dur, kind, dots, triplet = piece
    note = ET.SubElement(measure, "note")
    if spelled is None:
        ET.SubElement(note, "rest")
    else:
        letter, alter, octave = spelled
        p = ET.SubElement(note, "pitch")
        ET.SubElement(p, "step").text = "CDEFGAB"[letter]
        if alter:
            ET.SubElement(p, "alter").text = str(alter)
        ET.SubElement(p, "octave").text = str(octave)
    ET.SubElement(note, "duration").text = str(dur)
    if tie_stop:
        ET.SubElement(note, "tie", type="stop")
    if tie_start:
        ET.SubElement(note, "tie", type="start")
    ET.SubElement(note, "type").text = kind
    for _ in range(dots):
        ET.SubElement(note, "dot")
    if triplet:
        tm = ET.SubElement(note, "time-modification")
        ET.SubElement(tm, "actual-notes").text = "3"
        ET.SubElement(tm, "normal-notes").text = "2"
    if dead and spelled is not None:
        ET.SubElement(note, "notehead").text = "x"
    if tie_start or tie_stop:
        notations = ET.SubElement(note, "notations")
        if tie_stop:
            ET.SubElement(notations, "tied", type="stop")
        if tie_start:
            ET.SubElement(notations, "tied", type="start")


# Interwał od zapisu do brzmienia w stroju obniżonym o k półtonów: (stopnie, półtony).
# ½ tonu: E zapisane brzmi Es (stroje „Eb”), cały ton: E -> D, 1½: E -> Cis, 2: E -> C
TUNE_DOWN_INTERVAL = {0: (0, 0), 1: (0, -1), 2: (-1, -2), 3: (-2, -3), 4: (-2, -4)}


def notes_to_musicxml(notes: List[Dict], grid: BeatGrid, transpose: int = 0) -> Optional[str]:
    """`transpose` — o ile półtonów strój jest obniżony (tuning_info): nuty zapisane wyżej,
    a <transpose> mówi programom nutowym, jak to brzmi."""
    if not notes:
        return None
    bpb = grid.beats_per_bar
    capacity = bpb * DIVISIONS
    key = estimate_key([{**n, "pitch": n["pitch"] + transpose} for n in notes])
    # zapis jak w nutach basowych: oktawę wyżej, <transpose> mówi programom, jak to brzmi
    events = [(int(round(n["beat"] * DIVISIONS)), max(1, int(round(n["beats"] * DIVISIONS))),
               spell(n["pitch"] + 12 + transpose, key), n.get("tech") == "dead") for n in notes]
    n_measures = max(1, math.ceil(max(s + d for s, d, *_ in events) / capacity))

    root = ET.Element("score-partwise", version="4.0")
    score_part = ET.SubElement(ET.SubElement(root, "part-list"), "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Bass"
    part = ET.SubElement(root, "part", id="P1")

    for m in range(n_measures):
        measure = ET.SubElement(part, "measure", number=str(m + 1))
        if m == 0:
            attrs = ET.SubElement(measure, "attributes")
            ET.SubElement(attrs, "divisions").text = str(DIVISIONS)
            ET.SubElement(ET.SubElement(attrs, "key"), "fifths").text = str(key["fifths"])
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(bpb)
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "F"
            ET.SubElement(clef, "line").text = "4"
            diatonic, chromatic = TUNE_DOWN_INTERVAL[transpose]
            tr_el = ET.SubElement(attrs, "transpose")
            ET.SubElement(tr_el, "diatonic").text = str(diatonic)
            ET.SubElement(tr_el, "chromatic").text = str(chromatic)
            ET.SubElement(tr_el, "octave-change").text = "-1"
            direction = ET.SubElement(measure, "direction", placement="above")
            metro = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
            ET.SubElement(metro, "beat-unit").text = "quarter"
            ET.SubElement(metro, "per-minute").text = str(int(round(grid.bpm)))
            ET.SubElement(direction, "sound", tempo=str(int(round(grid.bpm))))

        m0, m1 = m * capacity, (m + 1) * capacity
        cursor = m0
        for s, d, p, dead in sorted(e for e in events if e[0] < m1 and e[0] + e[1] > m0):
            start, end = max(s, m0, cursor), min(s + d, m1)
            if end <= start:
                continue
            for piece in _pieces(start - cursor):
                _add_note(measure, None, piece)
            pieces = list(_pieces(end - start))
            for k, piece in enumerate(pieces):
                continues = k < len(pieces) - 1 or (s + d > m1 and end == m1)
                continued = k > 0 or start > s
                _add_note(measure, p, piece, tie_start=continues, tie_stop=continued, dead=dead)
            cursor = end
        for piece in _pieces(m1 - cursor):
            _add_note(measure, None, piece)

    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n' + ET.tostring(root, encoding="unicode"))
