"""Transkrypcja basu.

Domyślnie BassNet (bassnet.py): jedna mała sieć daje wysokość, początki nut i technikę gry.
Zapasowo tor wysokości CREPE / pyin -> nuty zakotwiczone w onsetach.

Tor zapasowy: wysokość dźwięku z trackera jest pewna w środku nuty, ale jego okno analizy spóźnia
początek (pyin ~90 ms) i nie widzi powtórzeń tego samego dźwięku. Dlatego:
  1. segmenty = ciągłe klatki z tą samą wysokością,
  2. segment dzielony na onsetach wewnątrz (powtórzenia),
  3. początek przyciągany do najbliższego onsetu przed nim (kompensacja opóźnienia),
  4. wysokość = mediana po ataku, z poprawką na odstrojenie całego nagrania.
"""
import copy
import dataclasses
import logging
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .rhythm import BeatGrid, beat_grids, main_grid, quantize, track_beats

log = logging.getLogger("basslift")

ENGINES = ("bassnet", "crepe", "pyin")
DEFAULT_ENGINE = "bassnet"

PYIN_FREQ_MIN = 30.0
# Najniższy bin CREPE to ~31.7 Hz — przy fmin poniżej torchcrepe maskuje wszystkie
# biny (periodicity = NaN, zero nut). C1 z zapasem, E1 (41 Hz) nadal w zakresie.
CREPE_FREQ_MIN = 32.71
BASS_FREQ_MAX = 262.0     # C4 — 17. próg struny G
BASS_MIDI_MIN = 23        # B0 (bas 5-strunowy)
BASS_MIDI_MAX = 60        # C4

MIN_NOTE = 0.05           # s — krótsze segmenty to artefakty
MAX_GAP = 0.06            # s — dziura bez tonu, którą jeszcze sklejamy w jedną nutę
SETTLE = 0.02             # s — atak pomijany przy liczeniu wysokości
ONSET_HOP = 256           # przy 22050 Hz = 11.6 ms
# suwak pewności 0 / 40 / 127 -> próg P(onset) i najniższa pewność nuty; środek z train/tune_decoder.py
BASSNET_ONSET = (0.2, 0.5, 0.8)
BASSNET_CONFIDENCE = (0.15, 0.5, 0.75)
MIN_RETUNE = 0.12         # półtony — od takiego odstrojenia nagranie jest przestrajane przed siecią
CREPE_BATCH = 32          # ~37 MB RAM na klatkę w batchu (im2col drugiej warstwy): 32 ≈ 1.6 GB

Progress = Optional[Callable[[float], None]]  # ułamek 0..1 bieżącego etapu


@dataclass
class PitchTrack:
    times: np.ndarray        # środek klatki [s]
    midi: np.ndarray         # ułamkowe MIDI, NaN gdy brak tonu
    confidence: np.ndarray   # voiced prob (pyin) / periodicity (CREPE), 0..1
    threshold: float         # próg pewności wybrany suwakiem
    latency: float           # jak bardzo tracker spóźnia początek nuty [s]
    engine: str = "crepe"    # żeby zmiana suwaka umiała przeliczyć próg


def slider_threshold(engine: str, slider: int) -> float:
    """Suwak 0..127 -> próg voiced prob (pyin) / periodicity (CREPE)."""
    if engine == "bassnet":
        return float(np.interp(slider, [0, 40, 127], BASSNET_ONSET))
    if engine == "pyin":
        return 0.10 + slider / 127 * 0.50
    return 0.21 + slider / 127 * 0.30


@dataclass
class Transcription:
    notes: List[Dict]        # skwantyzowane (z polami beat/beats)
    raw_notes: List[Dict]    # przed kwantyzacją — do ewaluacji
    grid: BeatGrid
    duration: float
    tuning_cents: float
    quantize_mode: str       # faktycznie użyta siatka (po rozstrzygnięciu „auto”)


# ────────────────────────────────────────────────
# Tory wysokości
# ────────────────────────────────────────────────
def track_pitch_crepe(y: np.ndarray, sr: int, slider: int, progress: Progress = None) -> PitchTrack:
    import librosa
    try:
        import torch
        import torchcrepe
    except ImportError as e:
        raise RuntimeError("Silnik CREPE wymaga pakietów torch i torchcrepe "
                           "(pip install torchcrepe)") from e
    from .separation import free_gpu_memory, torch_device

    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    hop = 160  # 10 ms
    # Ta sama pętla co torchcrepe.predict (dekodowanie też jest per batch), ale z postępem
    audio = torch.tensor(y16, dtype=torch.float32).unsqueeze(0)
    device = torch_device()
    n_batches = max(1, math.ceil((1 + len(y16) // hop) / CREPE_BATCH))
    f0s, pers = [], []
    try:
        with torch.no_grad():
            for i, frames in enumerate(torchcrepe.preprocess(audio, 16000, hop, CREPE_BATCH, device, pad=True)):
                probs = torchcrepe.infer(frames, "full", device)
                probs = probs.reshape(1, -1, torchcrepe.PITCH_BINS).transpose(1, 2)
                f0_b, per_b = torchcrepe.postprocess(probs, CREPE_FREQ_MIN, BASS_FREQ_MAX,
                                                     torchcrepe.decode.viterbi, False, True)
                f0s.append(f0_b.cpu())
                pers.append(per_b.cpu())
                if progress:
                    progress(min(1.0, (i + 1) / n_batches))
    finally:
        free_gpu_memory()
    f0, per = torch.cat(f0s, 1), torch.cat(pers, 1)
    per = torchcrepe.filter.median(per, 3)
    f0 = f0.squeeze(0).cpu().numpy()
    per = np.nan_to_num(per.squeeze(0).cpu().numpy())
    return PitchTrack(times=np.arange(len(f0)) * hop / 16000, midi=_hz_to_midi(f0), confidence=per,
                      threshold=slider_threshold("crepe", slider), latency=0.05, engine="crepe")


def track_pitch_pyin(y: np.ndarray, sr: int, slider: int, progress: Progress = None) -> PitchTrack:
    import librosa
    y22 = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
    hop = 512
    f0, voiced, prob = librosa.pyin(y22, fmin=PYIN_FREQ_MIN, fmax=BASS_FREQ_MAX, sr=22050,
                                    hop_length=hop, frame_length=4096)
    prob = np.where(voiced, np.nan_to_num(prob), 0.0)
    if progress:
        progress(1.0)  # librosa.pyin nie raportuje postępu
    return PitchTrack(times=librosa.times_like(f0, sr=22050, hop_length=hop),
                      midi=_hz_to_midi(f0), confidence=prob,
                      threshold=slider_threshold("pyin", slider), latency=0.14, engine="pyin")


def recording_tuning(y16: np.ndarray) -> float:
    """Odchyłka stroju nagrania od A=440 w półtonach (-0.5..0.5) ze szczytów widma.
    Liczona przed siecią, bo dźwięk w połowie między półtonami jest dla niej niejednoznaczny."""
    n = 8192
    starts = np.arange(0, max(1, len(y16) - n), 4000)
    starts = starts[::max(1, len(starts) // 400)]
    win = np.hanning(n)
    lo, hi = int(70 * n / 16000), int(700 * n / 16000)  # niżej bin FFT jest szerszy niż półton
    z = 0j
    for a in starts:
        seg = y16[a:a + n]
        if len(seg) < n:
            continue
        m = np.log(np.abs(np.fft.rfft(seg * win)) + 1e-9)
        mid = m[lo:hi]
        k = np.flatnonzero((mid > m[lo - 1:hi - 1]) & (mid >= m[lo + 1:hi + 1]) & (mid > mid.max() - 3.0)) + lo
        if not len(k):
            continue
        l, c, r = m[k - 1], m[k], m[k + 1]
        midi = 69 + 12 * np.log2((k + 0.5 * (l - r) / (l - 2 * c + r + 1e-12)) * 16000 / n / 440)
        z += np.sum(np.exp(c) * np.exp(2j * np.pi * midi))
    return float(np.angle(z) / (2 * np.pi)) if abs(z) > 0 else 0.0


def _pitch_certainty(pred: Dict[str, np.ndarray]) -> float:
    """Średnie prawdopodobieństwo najpewniejszej wysokości (cisza się nie liczy)."""
    return float(np.exp(pred["pitch"][:, :-1]).max(1).mean())


def predict_bassnet(y: np.ndarray, sr: int, progress: Progress = None) -> Dict[str, np.ndarray]:
    """Wynik sieci co 10 ms w czasie nagrania, plus `tuning` (półtony)."""
    from scipy.signal import resample_poly
    from . import bassnet
    g = math.gcd(sr, bassnet.SR)
    y16 = resample_poly(y, bassnet.SR // g, sr // g).astype(np.float32) if sr != bassnet.SR else y
    tuning, rate = recording_tuning(y16), 1.0
    if abs(tuning) < MIN_RETUNE:
        pred = bassnet.predict(y16, progress=progress)
    else:
        # odtwarzamy odrobinę wolniej / szybciej, żeby trafić w A=440. Pomiar mylą jednak równo powtarzane,
        # identyczne nuty (bas z sekwencera), więc zostaje wersja, której wysokości sieć jest pewniejsza
        half = lambda k: progress and (lambda f: progress((k + f) / 2))
        plain = bassnet.predict(y16, progress=half(0))
        rate = 2 ** (-tuning / 12)
        n = int(len(y16) / rate)
        pred = bassnet.predict(np.interp(np.arange(n) * rate, np.arange(len(y16)), y16).astype(np.float32),
                               progress=half(1))
        if _pitch_certainty(plain) >= _pitch_certainty(pred):
            pred, tuning, rate = plain, 0.0, 1.0
    return {"pitch": pred["pitch"].astype(np.float16), "onset": pred["onset"].astype(np.float16),
            "tech": pred["tech"].astype(np.float16), "level": pred["level"].astype(np.float16),
            "tuning": tuning, "rate": rate}


def notes_bassnet(pred: Dict[str, np.ndarray], threshold: float, rms_t: np.ndarray, rms: np.ndarray) -> List[Dict]:
    from . import bassnet
    found = bassnet.decode({k: pred[k].astype(np.float32) for k in ("pitch", "onset", "tech", "level")}, threshold)
    least = float(np.interp(threshold, BASSNET_ONSET, BASSNET_CONFIDENCE))
    loud_ref = np.percentile(rms, 98) + 1e-9
    out = []
    for n in found:
        confidence = n["confidence"] * (0.5 + 0.5 * n["onset"])
        if confidence < least:
            continue
        if not BASS_MIDI_MIN <= n["pitch"] <= BASS_MIDI_MAX + 7:
            continue
        start, end = n["start"] * pred["rate"], n["end"] * pred["rate"]
        attack = (rms_t >= start) & (rms_t <= start + 0.08)
        peak = float(np.max(rms[attack])) if np.any(attack) else 0.0
        out.append({"start": round(max(0.0, start), 4), "end": round(end, 4), "pitch": n["pitch"],
                    "velocity": int(np.clip(40 + 87 * peak / loud_ref, 40, 127)),
                    "confidence": round(confidence, 3),
                    "tech": bassnet.TECHS[n["tech"]]})
    return out


def _hz_to_midi(f0):
    f0 = np.asarray(f0, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 12.0 * np.log2(f0 / 440.0) + 69.0
    return np.where(np.isfinite(m) & (f0 > 0), m, np.nan)


def estimate_tuning(track: PitchTrack, voiced: np.ndarray) -> float:
    """Odchyłka stroju całego nagrania od A=440 w półtonach (-0.5..0.5), ważona pewnością."""
    if voiced.sum() < 20:
        return 0.0
    dev = track.midi[voiced] - np.round(track.midi[voiced])
    w = track.confidence[voiced]
    # średnia kołowa: odchyłki -0.49 i +0.49 półtonu leżą obok siebie
    z = np.sum(w * np.exp(2j * np.pi * dev)) / np.sum(w)
    return float(np.angle(z) / (2 * np.pi))


# ────────────────────────────────────────────────
# Onsety i energia
# ────────────────────────────────────────────────
def detect_onsets(y22: np.ndarray):
    """Onsety basu (22050 Hz) z przyrostu log-energii. Zwraca (czasy, siła 0..1).

    Spectral flux (domyślny w librosa) gubił ponowne uderzenia tej samej nuty i spóźniał
    się o ~23 ms; przyrost log-RMS łapie je z błędem ~5 ms (eval: F nut 0.82 -> 0.88
    syntetyka, 0.52 -> 0.56 Slakh po Demucs)."""
    import librosa
    rms = librosa.feature.rms(y=y22, frame_length=512, hop_length=ONSET_HOP)[0]
    log_rms = np.log(rms + 1e-4)
    env = np.maximum(0.0, np.diff(log_rms, prepend=log_rms[0]))
    env = env / (np.max(env) + 1e-9)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=22050, hop_length=ONSET_HOP, delta=0.07)
    return librosa.frames_to_time(frames, sr=22050, hop_length=ONSET_HOP), env[frames]


def rms_envelope(y22: np.ndarray):
    import librosa
    rms = librosa.feature.rms(y=y22, frame_length=1024, hop_length=ONSET_HOP)[0]
    return librosa.times_like(rms, sr=22050, hop_length=ONSET_HOP), rms


# ────────────────────────────────────────────────
# Segmentacja
# ────────────────────────────────────────────────
def segment_notes(track: PitchTrack, onsets: np.ndarray, onset_strength: np.ndarray,
                  rms_t: np.ndarray, rms: np.ndarray, tuning: float) -> List[Dict]:
    t = track.times
    hop = float(t[1] - t[0])
    midi = track.midi - tuning
    voiced = (track.confidence >= track.threshold) & np.isfinite(midi) \
        & (midi >= BASS_MIDI_MIN - 0.5) & (midi <= BASS_MIDI_MAX + 0.5)
    q = np.where(voiced, np.round(np.nan_to_num(midi)), -1).astype(int)
    q = _absorb_short_runs(q, min_run=max(2, int(round(0.03 / hop))))

    # 1) segmenty o stałej wysokości (krótkie dziury bez tonu sklejane)
    segs = []
    for i in np.flatnonzero(q >= 0):
        if segs and segs[-1]["pitch"] == q[i] and t[i] - t[segs[-1]["last"]] <= MAX_GAP + hop:
            segs[-1]["last"] = i
        else:
            segs.append({"first": i, "last": i, "pitch": int(q[i])})
    notes = [{"start": float(t[s["first"]]), "end": float(t[s["last"]] + hop), "pitch": s["pitch"]}
             for s in segs]

    # 2) powtórzenia: podział segmentu na onsetach wewnątrz niego (próg siły onsetu
    #    nie pomaga: Slakh +0.01, syntetyka -0.05 — realne linie basu to dużo powtórzeń)
    split = []
    for n in notes:
        cuts = [o for o in onsets if n["start"] + MIN_NOTE < o < n["end"] - MIN_NOTE]
        bounds = [n["start"], *cuts, n["end"]]
        split += [{**n, "start": a, "end": b} for a, b in zip(bounds, bounds[1:])]

    # 3) początek -> najmocniejszy onset w oknie opóźnienia trackera
    anchored = []
    for n in split:
        lo = n["start"] - track.latency
        if anchored:
            lo = max(lo, anchored[-1]["start"] + MIN_NOTE)
        win = (onsets >= lo) & (onsets <= n["start"] + 0.03)
        if np.any(win):
            n["start"] = float(onsets[win][np.argmax(onset_strength[win])])
        if anchored and anchored[-1]["end"] > n["start"]:
            anchored[-1]["end"] = n["start"]
        anchored.append(n)

    # 4) wysokość po ataku, pewność, głośność
    loud_ref = np.percentile(rms, 98) + 1e-9
    out = []
    for n in anchored:
        if n["end"] - n["start"] < MIN_NOTE:
            continue
        body = (t >= n["start"] + SETTLE) & (t < n["end"]) & voiced
        if np.any(body):
            n["pitch"] = int(np.round(np.median(midi[body])))
            conf = float(np.mean(track.confidence[body]))
        else:
            conf = track.threshold
        if not BASS_MIDI_MIN <= n["pitch"] <= BASS_MIDI_MAX:
            continue
        attack = (rms_t >= n["start"]) & (rms_t <= n["start"] + 0.08)
        peak = float(np.max(rms[attack])) if np.any(attack) else 0.0
        out.append({
            "start": round(n["start"], 4),
            "end": round(n["end"], 4),
            "pitch": n["pitch"],
            "velocity": int(np.clip(40 + 87 * peak / loud_ref, 40, 127)),
            "confidence": round(conf, 3),
        })
    return out


def _absorb_short_runs(q: np.ndarray, min_run: int) -> np.ndarray:
    """Krótkie wtrącenia innej wysokości (skoki oktawowe, ślizgi) wchłania sąsiedni dźwięk."""
    q = q.copy()
    n = len(q)
    i = 0
    while i < n:
        j = i
        while j < n and q[j] == q[i]:
            j += 1
        if q[i] >= 0 and j - i < min_run:
            prev_p = q[i - 1] if i > 0 else -1
            next_p = q[j] if j < n else -1
            fill = prev_p if prev_p >= 0 else next_p
            if prev_p >= 0 and next_p >= 0 and prev_p != next_p:
                fill = prev_p  # wtrącenie między dwoma dźwiękami: przedłuż poprzedni
            if fill >= 0:
                q[i:j] = fill
        i = j
    return q


# ────────────────────────────────────────────────
# Cały proces
# ────────────────────────────────────────────────
def to_mono(wav: np.ndarray) -> np.ndarray:
    """[kanały, próbki] / [próbki, kanały] / [próbki] -> [próbki] float32."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=0 if wav.shape[0] <= 2 else 1)
    return wav


@dataclass
class Analysis:
    """Kosztowna część transkrypcji — zależy tylko od audio i silnika, nie od suwaków."""
    grid: BeatGrid
    track: PitchTrack
    onsets: np.ndarray
    onset_strength: np.ndarray
    rms_t: np.ndarray
    rms: np.ndarray
    duration: float
    pred: Optional[Dict] = None   # wynik BassNet (track jest wtedy pusty)


def analyze(bass: np.ndarray, sr: int, mix: Optional[np.ndarray] = None,
            engine: str = DEFAULT_ENGINE, slider: int = 40,
            grid: Optional[BeatGrid] = None, track: Optional[PitchTrack] = None,
            on_stage: Optional[Callable[[str, float], None]] = None, pred: Optional[Dict] = None) -> Analysis:
    """`grid` / `track` można podać z cache (ewaluacja, ponowna transkrypcja) — reszta jest
    tania. `on_stage(etap, ułamek)` raportuje postęp etapów "beats" i "pitch"."""
    import librosa
    report = on_stage or (lambda stage, frac: None)
    y = to_mono(bass)
    duration = len(y) / sr

    if grid is None:
        report("beats", 0.0)
        grid = track_beats(to_mono(mix if mix is not None else bass), sr, duration)
    log.info("  Beaty: %.1f BPM, metrum %d/4", grid.bpm, grid.beats_per_bar)

    if engine == "bassnet":
        report("pitch", 0.0)
        pred = pred or predict_bassnet(y, sr, progress=lambda f: report("pitch", f))
        rms_t, rms = rms_envelope(librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y)
        none = np.zeros(0)
        track = PitchTrack(none, none, none, slider_threshold(engine, slider), 0.0, engine)
        return Analysis(grid, track, none, none, rms_t, rms, duration, pred)

    if track is None:
        report("pitch", 0.0)
        tracker = track_pitch_pyin if engine == "pyin" else track_pitch_crepe
        track = tracker(y, sr, slider, progress=lambda f: report("pitch", f))
    y22 = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
    onsets, strength = detect_onsets(y22)
    rms_t, rms = rms_envelope(y22)
    return Analysis(grid, track, onsets, strength, rms_t, rms, duration)


def with_slider(a: Analysis, slider: int) -> Analysis:
    """Ta sama analiza z innym progiem pewności — bez ponownego liczenia wysokości."""
    track = dataclasses.replace(a.track, threshold=slider_threshold(a.track.engine, slider))
    return dataclasses.replace(a, track=track)


def finish(a: Analysis, quantize_mode: str = "auto") -> Transcription:
    """Segmentacja i kwantyzacja — szybkie, można powtarzać przy zmianie ustawień."""
    if getattr(a, "pred", None):      # starsze analizy z biblioteki nie mają tego pola
        tuning = a.pred["tuning"]
        raw = notes_bassnet(a.pred, a.track.threshold, a.rms_t, a.rms)
    else:
        voiced = (a.track.confidence >= a.track.threshold) & np.isfinite(a.track.midi)
        tuning = estimate_tuning(a.track, voiced)
        raw = segment_notes(a.track, a.onsets, a.onset_strength, a.rms_t, a.rms, tuning)
    log.info("  Strój: %+.0f centów względem A=440", tuning * 100)
    grid = copy.deepcopy(a.grid)  # quantize przesuwa numerację taktów
    notes = quantize(raw, grid, quantize_mode)
    if quantize_mode == "auto":
        used = {n["sub"] for n in notes}
        quantize_mode = main_grid(beat_grids(raw, a.grid))
        if len(used) > 1:
            quantize_mode = "mixed"
    return Transcription(notes=notes, raw_notes=raw, grid=grid, duration=a.duration,
                         tuning_cents=round(tuning * 100, 1), quantize_mode=quantize_mode)


def transcribe(bass: np.ndarray, sr: int, mix: Optional[np.ndarray] = None,
               engine: str = DEFAULT_ENGINE, slider: int = 40, quantize_mode: str = "auto") -> Transcription:
    return finish(analyze(bass, sr, mix, engine, slider), quantize_mode)
