"""Rytm: beaty, pierwsze miary taktu, metrum i kwantyzacja nut do siatki beatów.

Siatka pochodzi z trackera beatów uruchamianego na pełnym miksie, więc kreski taktowe
leżą tam, gdzie w utworze, a zmiany tempa nie rozjeżdżają kwantyzacji
(stary kod liczył stałą siatkę 60/BPM od 0 s).
"""
import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

log = logging.getLogger("basslift")

SUBDIVISIONS = {"8": 2, "16": 4, "8t": 3, "16t": 6}   # podziały na jeden beat (ćwierćnutę)

_beat_model = None


@dataclass
class BeatGrid:
    times: np.ndarray       # czasy beatów [s] pokrywające cały utwór (z ekstrapolacją)
    positions: np.ndarray   # pozycja muzyczna beatu w ćwierćnutach; 0 = „raz” taktu 1
    beats_per_bar: int
    bpm: float

    def to_beats(self, t):
        return _interp(t, self.times, self.positions)

    def to_seconds(self, b):
        return _interp(b, self.positions, self.times)

    def shift_bars(self, bars: int):
        self.positions = self.positions - bars * self.beats_per_bar

    def bar_tempos(self, n_bars: int) -> List[float]:
        """Średnie tempo każdego taktu (do mapy tempa w MIDI)."""
        tempos = []
        for bar in range(n_bars):
            b0 = bar * self.beats_per_bar
            dur = self.to_seconds(b0 + self.beats_per_bar) - self.to_seconds(b0)
            tempos.append(60.0 * self.beats_per_bar / dur if dur > 0 else self.bpm)
        return tempos


def _interp(x, xp, fp):
    """np.interp z liniową ekstrapolacją poza zakresem."""
    x = np.asarray(x, dtype=float)
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    if np.any(lo):
        y = np.where(lo, fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0]), y)
    if np.any(hi):
        y = np.where(hi, fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]), y)
    return y if y.ndim else float(y)


# ────────────────────────────────────────────────
# Tracking beatów
# ────────────────────────────────────────────────
def track_beats(mix: np.ndarray, sr: int, duration: float) -> BeatGrid:
    """mix: [próbki] lub [próbki, kanały]. Zwraca siatkę beatów dla całego utworu."""
    return build_grid(*beats_from_activations(detect_beats(mix, sr)), duration)


def detect_beats(mix: np.ndarray, sr: int) -> Dict:
    """Kosztowna część: aktywacje sieci (`beat`, `down`: logity, 50 kl./s) albo gotowe beaty z librosy."""
    try:
        return _beat_this(mix, sr)
    except ImportError:
        log.warning("  beat_this niedostępny — fallback na librosa.beat_track (bez pierwszych miar)")
        beats, downbeats = _librosa_beats(mix, sr)
        return {"beats": beats, "downbeats": downbeats}


def _beat_this(mix, sr) -> Dict:
    global _beat_model
    from beat_this.inference import Audio2Frames
    if _beat_model is None:
        # CPU jest tu szybszy od MPS (mały model, narzut transferu) — ~0.2 s na 20 s audio
        _beat_model = Audio2Frames(checkpoint_path="final0", device="cpu")
    beat, down = _beat_model(mix, sr)
    return {"beat": beat.float().cpu().numpy().ravel(), "down": down.float().cpu().numpy().ravel()}


# ────────────────────────────────────────────────
# Beaty z aktywacji: jedno ciągłe metrum dla całego utworu
# ────────────────────────────────────────────────
BEAT_FPS = 50
METERS = (4, 3, 5, 7, 2, 6)       # 2 i 6 tylko jako sygnał, że sieć liczy półnuty albo triole
BEAT_PERIODS = np.arange(13, 56)   # klatki na beat: 230..55 BPM
TEMPO_CHANGE_COST = 300.0          # kara za względną zmianę tempa między beatami
TEMPO_JITTER_COST = 1.0
TEMPO_PRIOR = (0.3, 26.0, 0.6)     # waga, typowy okres (115 BPM), szerokość w oktawach


def beats_from_activations(act: Dict):
    """-> (beaty, pierwsze miary). Wybieranie samych szczytów gubiło albo dodawało pojedyncze beaty, a wtedy
    wszystkie dalsze kreski taktowe stały w złym miejscu (63 utwory Slakha: F kresek 0,50, tu 0,86).
    Zamiast tego szukamy najlepszej ścieżki beat po beacie: równe tempo, stała liczba beatów w takcie."""
    if "beats" in act:
        return act["beats"], act["downbeats"]
    if len(act["beat"]) < 4 * BEAT_PERIODS[-1] or np.max(act["beat"]) < 0:
        return np.zeros(0), np.zeros(0)
    # metrum z najwyżej 90 s ze środka utworu (starcza, a liczenie wszystkich na całości trwałoby dłużej)
    skip = max(0, len(act["beat"]) - 90 * BEAT_FPS) // 2
    middle = slice(skip, len(act["beat"]) - skip)
    paths = {bpb: _bar_path(act["beat"][middle], act["down"][middle], bpb) for bpb in METERS}
    ranking = sorted(paths, key=lambda bpb: -paths[bpb][0])
    meter = ranking[0]
    bpm = 60 * BEAT_FPS / float(np.median(np.diff(paths[meter][1])))
    halves, triplets = meter == 2 and bpm < 90, meter == 6 and bpm > 140
    if meter in (2, 6) and not (halves or triplets):   # „raz” co pół taktu, dwa takty 3/4: zwykłe metrum
        meter = next(m for m in ranking if m not in (2, 6))
    _, frames, count = _bar_path(act["beat"], act["down"], meter)
    times = _refine_beats(frames, act["beat"])
    down = times[count == 0]
    if halves:                       # sieć liczy półnuty: 2/4 @ 68 to 4/4 @ 136
        times = _subdivide(times, 2)
    elif triplets and len(down) > 1:  # shuffle: 6 „beatów” w takcie to triole w 4/4
        times = _subdivide(down, 4)
    return times, down


def _subdivide(times, parts: int):
    """Równy podział każdego odstępu między kolejnymi czasami na `parts` części."""
    k = np.arange((len(times) - 1) * parts + 1) / parts
    return _interp(k, np.arange(len(times), dtype=float), times)


def _bar_path(beat, down, bpb: int):
    """Viterbi po (klatka beatu, numer beatu w takcie, okres). -> (wynik, klatki beatów, numery)."""
    def evidence(x):                     # szczyt może wypaść klatkę obok
        p = np.pad(x, 1, mode="edge")
        return np.clip(np.maximum(np.maximum(p[:-2], p[2:]) - 0.7, x), -4.0, 5.0)
    t_n, periods, k_n, last = len(beat), BEAT_PERIODS, len(BEAT_PERIODS), int(BEAT_PERIODS[-1])
    # okres to liczba całkowita klatek, więc równe 140 BPM (21,4 klatki) to na zmianę 21 i 22: ±1 jest tanie
    step = np.abs(periods[:, None] - periods[None, :])
    change = -TEMPO_CHANGE_COST * np.maximum(step - 1, 0) / periods[None, :] - TEMPO_JITTER_COST * (step > 0)
    weight, centre, width = TEMPO_PRIOR
    prior = -weight * 0.5 * (np.log2(periods / centre) / width) ** 2
    obs = np.repeat(evidence(beat)[:, None], bpb, 1)
    obs[:, 0] += evidence(down)
    before = (np.arange(bpb) - 1) % bpb
    score = np.zeros((t_n + last, bpb, k_n), np.float32)   # `last` klatek zapasu: start w dowolnej chwili
    back = np.zeros((t_n, bpb, k_n), np.int16)
    for t in range(t_n):
        cand = score[t + last - periods][:, before] + change[:, None, :]    # [okres, beat, poprzedni okres]
        j = cand.argmax(2)
        best = np.take_along_axis(cand, j[..., None], 2)[..., 0]
        score[t + last] = (best + prior[:, None]).T + obs[t][:, None]
        back[t] = j.T
    tail = score[-last:].reshape(last, -1).max(1)
    t = t_n - last + int(np.argmax(tail))
    b, k = np.unravel_index(int(np.argmax(score[t + last])), (bpb, k_n))
    total, path = float(score[t + last, b, k]), []
    while t >= 0:
        path.append((t, b))
        t, b, k = t - periods[k], (b - 1) % bpb, back[t, b, k]
    frames, count = np.array(path[::-1]).T
    return total, frames, count


def _refine_beats(frames, beat) -> np.ndarray:
    """Klatka (20 ms) -> czas: środek ciężkości aktywacji wokół beatu; przy słabej zostaje klatka."""
    out = []
    for t in frames:
        a, b = max(0, t - 2), min(len(beat), t + 3)
        near = beat[a:b]
        w = np.exp(0.5 * np.clip(near, -8, 8))
        out.append(float(np.sum(np.arange(a, b) * w) / np.sum(w)) if near.max() > -1.5 else float(t))
    return np.array(out) / BEAT_FPS


def _librosa_beats(mix, sr):
    import librosa
    y = mix.mean(axis=1) if mix.ndim == 2 else mix
    _, frames = librosa.beat.beat_track(y=y.astype(np.float32), sr=sr)
    beats = librosa.frames_to_time(frames, sr=sr)
    return beats, beats[::4]


def _beats_per_bar(beats, downbeats):
    db_idx = sorted({int(np.argmin(np.abs(beats - d))) for d in downbeats})
    counts = [b - a for a, b in zip(db_idx, db_idx[1:]) if 2 <= b - a <= 7]
    return (Counter(counts).most_common(1)[0][0] if counts else 4), db_idx


def build_grid(beats, downbeats, duration: float) -> BeatGrid:
    beats = np.asarray(beats, float)
    if len(beats) < 4:  # cisza albo brak pulsu — siatka 120 BPM od zera
        beats = np.arange(0.0, max(duration, 2.0) + 0.5, 0.5)
        downbeats = beats[::4]
    period = float(np.median(np.diff(beats)))
    beats_per_bar, db_idx = _beats_per_bar(beats, downbeats)
    first_db = db_idx[0] if db_idx else 0

    # Dociągnij siatkę do 0 s i za koniec utworu stałym okresem z brzegów
    p_head = float(np.median(np.diff(beats[:5])))
    p_tail = float(np.median(np.diff(beats[-5:])))
    n_head = int(math.ceil(beats[0] / p_head)) + 1
    n_tail = int(math.ceil(max(duration - beats[-1], 0) / p_tail)) + 2
    head = beats[0] - p_head * np.arange(n_head, 0, -1)
    tail = beats[-1] + p_tail * np.arange(1, n_tail + 1)
    times = np.concatenate([head, beats, tail])
    first_db += n_head

    # Takt 1 zaczyna się na ostatniej pierwszej mierze <= pierwszego beatu siatki
    origin = first_db - int(math.ceil(first_db / beats_per_bar)) * beats_per_bar
    positions = np.arange(len(times), dtype=float) - origin
    return BeatGrid(times=times, positions=positions, beats_per_bar=int(beats_per_bar),
                    bpm=round(60.0 / period, 1))


# ────────────────────────────────────────────────
# Kwantyzacja
# ────────────────────────────────────────────────
# Podziały beatu w trybie „auto” i kary za podział inny niż w większości utworu: w utworze szesnastkowym
# triola musi być wyraźna, w shuffle'u wyraźna musi być szesnastka
AUTO_GRIDS = [("16", np.arange(5) / 4), ("8t", np.arange(4) / 3), ("16t", np.arange(7) / 6)]
GRID_PENALTY = {"16": (0.0, 1.5, 4.0), "8t": (1.0, 0.0, 3.0)}
GRID_SWITCH = 1.5          # kara za zmianę podziału z beatu na beat
ONSET_SPREAD = 0.014       # s — typowy rozrzut początków nut względem równej siatki


def note_offset(pos: np.ndarray, bpm: float) -> float:
    """O ile beatów basista gra przed (−) albo za (+) siatką w całym utworze: mediana nut leżących blisko
    beatów. Bez tego ósemki grane 30 ms za wcześnie wyglądają przy szybkim tempie jak triole."""
    dev = pos - np.round(pos)
    near = dev[np.abs(dev) < 0.17]
    limit = 0.045 * bpm / 60
    return float(np.clip(np.median(near), -limit, limit)) if len(near) >= 8 else 0.0


def beat_grids(notes: List[Dict], grid: BeatGrid) -> Dict[int, str]:
    """Tryb „auto”: podział (1/16, 1/8T, 1/16T) dla każdego beatu z nutami. Wybór dla całego utworu naraz
    (Viterbi), więc pojedyncza nierówno zagrana nuta nie robi z szesnastek trioli, a shuffle, triole
    w przejściu i zwykłe szesnastki mogą być w jednym utworze."""
    if not notes:
        return {}
    pos = np.atleast_1d(grid.to_beats([n["start"] for n in notes]))
    pos = pos - note_offset(pos, grid.bpm)
    sigma = ONSET_SPREAD * grid.bpm / 60 + 0.02
    by_beat: Dict[int, List[float]] = {}
    for x in pos:
        k = int(math.floor(x + 1 / 12))      # nuta tuż przed beatem należy do niego
        by_beat.setdefault(k, []).append(x - k)
    beats = sorted(by_beat)
    cost = np.zeros((len(beats), len(AUTO_GRIDS)))
    split = np.zeros(len(beats), bool)       # czy w beacie jest nuta między uderzeniami
    for i, k in enumerate(beats):
        f = np.array(by_beat[k])
        for g, (_, points) in enumerate(AUTO_GRIDS):
            dist = np.abs(f[:, None] - points[None])
            slots = dist.argmin(1)
            fit = np.minimum(dist.min(1) ** 2 / (2 * sigma ** 2), 6.0)
            inside = (slots > 0) & (slots < len(points) - 1)      # nuty na beacie pasują do każdego podziału
            cost[i, g] = fit.sum() + 4.0 * (len(slots) - len(set(slots))) \
                + inside.sum() * math.log(len(points) - 1)
            split[i] |= inside.any()
    feel = AUTO_GRIDS[int(cost[:, :2].sum(0).argmin())][0]
    cost += split[:, None] * np.array(GRID_PENALTY[feel])
    total, back = cost[0], []
    for i in range(1, len(beats)):
        gap = min(beats[i] - beats[i - 1], 4)
        step = total[:, None] + GRID_SWITCH / gap * (1 - np.eye(len(AUTO_GRIDS)))
        back.append(step.argmin(0))
        total = step.min(0) + cost[i]
    g = int(total.argmin())
    out = {beats[-1]: AUTO_GRIDS[g][0]}
    for i in range(len(beats) - 2, -1, -1):
        g = int(back[i][g])
        out[beats[i]] = AUTO_GRIDS[g][0]
    return out


def main_grid(grids: Dict[int, str]) -> str:
    """Najczęstszy podział — do opisu wyniku."""
    return Counter(grids.values()).most_common(1)[0][0] if grids else "16"


def quantize(notes: List[Dict], grid: BeatGrid, mode: str = "16") -> List[Dict]:
    """Przyciąga nuty do podziałów beatu. Dodaje pola `beat` (pozycja od „raz” taktu 1,
    w ćwierćnutach) i `beats` (długość); `start`/`end` przelicza z powrotem na sekundy."""
    if not notes:
        return []
    raw_starts = np.atleast_1d(grid.to_beats([n["start"] for n in notes]))
    raw_ends = np.atleast_1d(grid.to_beats([n["end"] for n in notes]))
    offset = note_offset(raw_starts, grid.bpm)
    raw_starts, raw_ends = raw_starts - offset, raw_ends - offset
    if mode == "auto":
        grids = beat_grids(notes, grid)
        default = SUBDIVISIONS[main_grid(grids)]
        subs = np.array([SUBDIVISIONS[grids[int(math.floor(x + 1 / 12))]] for x in raw_starts])
        end_subs = np.array([SUBDIVISIONS.get(grids.get(int(math.floor(x + 1 / 12))), default) for x in raw_ends])
    else:
        subs = end_subs = np.full(len(notes), SUBDIVISIONS.get(mode, 4))
    starts = np.round(raw_starts * subs) / subs
    ends = np.round(raw_ends * end_subs) / end_subs

    # Na jednej pozycji zostaje najpewniejsza nuta
    best: Dict[float, Dict] = {}
    rank = lambda n: (n.get("tech") != "dead", n["confidence"])   # martwa nuta ustępuje zwykłej
    for n, b0, b1, sub in zip(notes, starts, ends, subs):
        q = {**n, "beat": round(float(b0), 6), "beats": round(max(float(b1 - b0), 1 / sub), 6), "sub": int(sub)}
        if q["beat"] not in best or rank(q) > rank(best[q["beat"]]):
            best[q["beat"]] = q
    out = [best[k] for k in sorted(best)]

    # Monofonia: nuta kończy się najpóźniej tam, gdzie zaczyna się następna
    for a, b in zip(out, out[1:]):
        a["beats"] = round(min(a["beats"], b["beat"] - a["beat"]), 6)

    # Takt 1 = takt z pierwszą nutą (bez pustych taktów intro)
    lead_bars = int(math.floor(out[0]["beat"] / grid.beats_per_bar))
    if lead_bars:
        grid.shift_bars(lead_bars)
        for n in out:
            n["beat"] = round(n["beat"] - lead_bars * grid.beats_per_bar, 6)

    for n in out:
        # nuta tuż po 0 s może trafić na beat ekstrapolowany przed początkiem nagrania
        n["start"] = round(max(0.0, float(grid.to_seconds(n["beat"]))), 4)
        n["end"] = round(max(n["start"] + 1e-3, float(grid.to_seconds(n["beat"] + n["beats"]))), 4)
    return out
