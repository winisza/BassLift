"""BassNet: mała sieć do transkrypcji basu (wysokość, początki nut, technika gry) i dekoder nut.

Zastępuje CREPE + detektor onsetów. CREPE (22 mln parametrów) zna tylko wysokość w oknie 64 ms i nie wie,
gdzie zaczyna się nuta; BassNet uczył się na basie, więc dostaje atak, powtórzenia, legato i martwe nuty
z tego samego przebiegu. Uczenie: train/ (dane, licencje i komendy w train/README.md).
"""
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
HOP = 160                       # 10 ms
FPS = SR / HOP
PITCH_LO, N_PITCH = 21, 48      # A0..G#4; aplikacja używa 23..67
BINS = 3                        # biny na półton
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 8)
SPEC_LO, SPEC_SEMI = PITCH_LO - 13, N_PITCH + 13 + 37
TECHS = ["normal", "slap", "pop", "dead", "legato", "slide", "harmonic"]
DEAD, LEGATO, SLIDE, HARMONIC = 3, 4, 5, 6
WEIGHTS = Path(__file__).with_name("bassnet.pt")

Progress = Optional[Callable[[float], None]]


# ────────────────────────────────────────────────
# Cechy: dwa widma w skali półtonowej (dokładne w wysokości / dokładne w czasie) + mel ataku
# ────────────────────────────────────────────────
def _log_bank(n_fft: int, win: int) -> torch.Tensor:
    """[biny log, biny FFT]: trójkąty o szerokości co najmniej jednego bina FFT."""
    freqs = np.arange(n_fft // 2 + 1) * SR / n_fft
    midi = SPEC_LO + np.arange(SPEC_SEMI * BINS) / BINS
    f0 = 440 * 2 ** ((midi - 69) / 12)
    half = np.maximum(f0 * (2 ** (1 / (12 * BINS)) - 1), SR / n_fft)
    bank = np.maximum(0, 1 - np.abs(freqs[None] - f0[:, None]) / half[:, None])
    bank /= np.maximum(bank.sum(1, keepdims=True), 1e-9)
    bank[f0 > SR / 2] = 0
    return torch.tensor(bank, dtype=torch.float32)


def _mel_bank(n_fft: int, n_mels: int) -> torch.Tensor:
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(40), mel(SR / 2), n_mels + 2) / 2595) - 1)
    freqs = np.arange(n_fft // 2 + 1) * SR / n_fft
    up = (freqs[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - freqs[None]) / (edges[2:] - edges[1:-1])[:, None]
    bank = np.maximum(0, np.minimum(up, down))
    bank /= np.maximum(bank.sum(1, keepdims=True), 1e-9)
    return torch.tensor(bank, dtype=torch.float32)


class Features(nn.Module):
    N_MELS = 48

    def __init__(self):
        super().__init__()
        self.specs = ((8192, 4096), (4096, 1024))
        for i, (n_fft, win) in enumerate(self.specs):
            self.register_buffer(f"bank{i}", _log_bank(n_fft, win), persistent=False)
            self.register_buffer(f"win{i}", torch.hann_window(win), persistent=False)
        self.register_buffer("mel", _mel_bank(512, self.N_MELS), persistent=False)
        self.register_buffer("winm", torch.hann_window(400), persistent=False)

    def _mag(self, x, n_fft, win, window):
        s = torch.stft(F.pad(x, (n_fft // 2, n_fft // 2)), n_fft, HOP, win, window, center=False, return_complex=True)
        return s.abs() / window.sum()

    def forward(self, x):
        """[B, próbki] -> ([B, 2, T, biny], [B, mel, T])"""
        log = lambda m: torch.log10(m + 1e-5) / 2.5 + 1.0
        specs = []
        for i, (n_fft, win) in enumerate(self.specs):
            m = self._mag(x, n_fft, win, getattr(self, f"win{i}"))
            specs.append(log(torch.matmul(getattr(self, f"bank{i}"), m)).transpose(1, 2))
        mel = log(torch.matmul(self.mel, self._mag(x, 512, 400, self.winm)))
        return torch.stack(specs, 1), mel


# ────────────────────────────────────────────────
# Sieć
# ────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k, stride=(1, 1), groups=1):
        super().__init__()
        pad = (k[0] // 2, k[1] // 2)
        self.conv = nn.Conv2d(cin, cout, k, stride, pad, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.gelu(self.norm(self.conv(x)))


class TimeBlock(nn.Module):
    """Splot rozszerzany w czasie (rozdzielny): kontekst rośnie wykładniczo, koszt liniowo."""

    def __init__(self, dim, dilation, drop=0.1):
        super().__init__()
        self.depth = nn.Conv1d(dim, dim, 5, padding=2 * dilation, dilation=dilation, groups=dim, bias=False)
        self.norm = nn.BatchNorm1d(dim)
        self.up = nn.Conv1d(dim, 2 * dim, 1)
        self.down = nn.Conv1d(dim, dim, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.down(F.glu(self.up(self.norm(self.depth(x))), 1)))


class BassNet(nn.Module):
    """Część splotowa jest wspólna dla wszystkich wysokości (przesunięcie = transpozycja), więc rzadkie
    dźwięki, np. struna B, korzystają z tego, czego sieć nauczyła się na częstych."""

    def __init__(self, ch=24, hid=224, dilations=(1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.features = Features()
        idx = [[(p * BINS + b) + round((PITCH_LO - SPEC_LO + 12 * math.log2(h)) * BINS)
                for p in range(N_PITCH) for b in range(BINS)] for h in HARMONICS]
        self.register_buffer("harm", torch.tensor(idx).clamp(0, SPEC_SEMI * BINS - 1), persistent=False)
        self.c1 = ConvBlock(2 * len(HARMONICS), ch, (3, 5))
        self.c2 = ConvBlock(ch, ch, (3, 3))
        self.c3 = ConvBlock(ch, 2 * ch, (1, 3), stride=(1, 3))        # -> półtony
        self.d4 = ConvBlock(2 * ch, 2 * ch, (1, 25), groups=ch // 4)  # kontekst dwóch oktaw
        self.p4 = ConvBlock(2 * ch, 2 * ch, (1, 1))
        self.squeeze = nn.Conv2d(2 * ch, 6, 1)
        self.mel1 = nn.Sequential(nn.Conv1d(Features.N_MELS, 96, 3, padding=1, bias=False), nn.BatchNorm1d(96), nn.GELU(),
                                  nn.Conv1d(96, 64, 3, padding=1, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.proj = nn.Linear(6 * N_PITCH + 64, hid)
        self.time = nn.Sequential(*[TimeBlock(hid, d) for d in dilations])
        self.pitch_local = nn.Conv2d(2 * ch, 1, (5, 1), padding=(2, 0))
        self.pitch_ctx = nn.Linear(hid, N_PITCH + 1)               # + „cisza”
        self.onset = nn.Sequential(nn.Linear(hid + 64, 64), nn.GELU(), nn.Linear(64, 1))
        self.tech = nn.Sequential(nn.Linear(hid + 64, 64), nn.GELU(), nn.Linear(64, len(TECHS)))

    def forward(self, audio):
        """[B, próbki] -> logity: pitch [B, T, 49] (ostatni = cisza), onset [B, T], tech [B, T, 7]"""
        spec, mel = self.features(audio)
        b, c, t, _ = spec.shape
        x = spec[..., self.harm]                                       # [B, 2, T, H, biny]
        x = x.permute(0, 1, 3, 2, 4).reshape(b, c * len(HARMONICS), t, -1)
        x = self.c1(x)
        x = x + self.c2(x)
        x = self.c3(x)
        x = x + self.p4(self.d4(x))
        m = self.mel1(mel).transpose(1, 2)
        s = self.squeeze(x).permute(0, 2, 1, 3).reshape(b, t, -1)
        h = self.time(F.gelu(self.proj(torch.cat([s, m], -1))).transpose(1, 2)).transpose(1, 2)
        local = self.pitch_local(x)[:, 0]
        pitch = self.pitch_ctx(h) + F.pad(local, (0, 1))
        hm = torch.cat([h, m], -1)
        return pitch, self.onset(hm)[..., 0], self.tech(hm)


# ────────────────────────────────────────────────
# Wnioskowanie
# ────────────────────────────────────────────────
def normalize(y: np.ndarray) -> np.ndarray:
    """Głośność liczona z głośnych fragmentów (cisza na początku utworu nie przesuwa poziomu)."""
    n = len(y) // 1600 * 1600
    if n == 0:
        return y.astype(np.float32)
    rms = np.sqrt(np.mean(y[:n].reshape(-1, 1600) ** 2, 1))
    return (y * (0.1 / (np.percentile(rms, 90) + 1e-7))).astype(np.float32)


_net = None


def load(path: Path = WEIGHTS) -> BassNet:
    global _net
    if _net is None or path != WEIGHTS:
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = BassNet(**state["config"])
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state["weights"].items()},
                            strict=False)
        net.eval()
        if path != WEIGHTS:
            return net
        _net = net
    return _net


def predict(y16: np.ndarray, net: Optional[BassNet] = None, progress: Progress = None,
            chunk_s: float = 30.0, margin_s: float = 1.5) -> Dict[str, np.ndarray]:
    """Cały utwór w kawałkach z marginesem. Zwraca log P(wysokość), P(onset), P(technika) co 10 ms.
    Liczone na CPU: sieć jest tak mała, że kopiowanie na GPU kosztowałoby więcej niż same obliczenia."""
    net = net or load()
    y = normalize(y16)
    total = 1 + len(y) // HOP
    step, margin = int(chunk_s * FPS), int(margin_s * FPS)
    pitch, onset, tech = [], [], []
    with torch.inference_mode():
        for a in range(0, total, step):
            b = min(total, a + step)
            lo, hi = max(0, a - margin), min(total, b + margin)
            seg = y[lo * HOP:(hi - 1) * HOP + 1]
            seg = np.pad(seg, (0, (hi - lo - 1) * HOP + 1 - len(seg)))
            p, o, k = net(torch.from_numpy(seg)[None])
            cut = slice(a - lo, b - lo)
            pitch.append(F.log_softmax(p[0, cut], -1).numpy())
            onset.append(torch.sigmoid(o[0, cut]).numpy())
            tech.append(torch.softmax(k[0, cut], -1).numpy())
            if progress:
                progress(b / total)
    return {"pitch": np.concatenate(pitch), "onset": np.concatenate(onset), "tech": np.concatenate(tech),
            "level": _level(y, total)}


def _level(y: np.ndarray, total: int) -> np.ndarray:
    """Głośność co 10 ms (okno 20 ms) w dB względem głośnych fragmentów nagrania."""
    power = np.pad(np.square(y, dtype=np.float64), (HOP, 2 * HOP))
    csum = np.concatenate([[0.0], np.cumsum(power)])
    at = np.arange(total) * HOP
    db = 10 * np.log10((csum[np.minimum(at + 2 * HOP, len(csum) - 1)] - csum[np.minimum(at, len(csum) - 1)]) / (2 * HOP) + 1e-9)
    return (db - np.percentile(db, 95)).astype(np.float32)


# ────────────────────────────────────────────────
# Dekodowanie: najlepsza ścieżka po stanach (wysokość albo cisza)
# ────────────────────────────────────────────────
DEAD_RISE_DB, DEAD_LEVEL_DB = 7.0, -15.0     # skok głośności w ataku; poziom względem głośnych miejsc


def _is_dead(pred: Dict[str, np.ndarray], onset: np.ndarray, t: int) -> bool:
    """Martwa nuta: atak bez wyraźnej wysokości. Sama etykieta techniki nie starcza — krótkie staccato ją
    dostaje mimo wyraźnej wysokości, a prawdziwe martwe nuty (z resztką dźwięku) nie zawsze.
    Musi też zrobić się głośniej: puszczenie struny brzmi podobnie, ale niczego nie uderza."""
    pitch = float(np.exp(pred["pitch"][t + 2:t + 9, :-1]).mean(0).max()) if t + 3 < len(onset) else 1.0
    tech = float(pred["tech"][max(0, t - 1):t + 2, DEAD].mean())
    level = pred.get("level")
    if level is not None:
        after = float(level[t:t + 6].max())
        if after - float(level[max(0, t - 4):t + 1].min()) < DEAD_RISE_DB or after < DEAD_LEVEL_DB:
            return False
    return (pitch < 0.5 and tech >= 0.3) or (pitch < 0.35 and onset[t] > 0.6)


def decode(pred: Dict[str, np.ndarray], threshold: float = 0.5, change_cost: float = 8.0,
           min_note: float = 0.04) -> List[Dict]:
    """Viterbi: w każdej klatce brzmi jedna wysokość albo cisza. Nowa nuta kosztuje tym mniej, im wyższe
    P(onset); zmiana wysokości bez onsetu jest możliwa, ale droga. `threshold` przesuwa punkt równowagi.
    Wartości domyślne z train/tune_decoder.py (walidacja)."""
    logp, on = pred["pitch"], np.clip(pred["onset"], 1e-4, 1 - 1e-4)
    t_n, s_n = logp.shape
    sil = s_n - 1
    bias = math.log(threshold / (1 - threshold))
    # onset liczy się w swoim maksimum — szum obok nie tworzy drugiej nuty
    pad = np.pad(on, 2)
    peak = np.max(np.stack([pad[i:i + t_n] for i in (0, 1, 3, 4)]), 0) <= on
    gain = np.where(peak, np.log(on / (1 - on)) - bias, -8.0)          # logit względem progu
    score = np.empty((t_n, s_n), np.float32)
    back = np.empty((t_n, s_n), np.int16)
    new = np.zeros((t_n, s_n), bool)
    score[0] = logp[0]
    score[0, :sil] -= change_cost
    back[0] = np.arange(s_n)
    new[0, :sil] = True
    for t in range(1, t_n):
        prev = score[t - 1]
        best = int(np.argmax(prev))
        enter = prev[best] + min(gain[t], 4.0) - (0 if gain[t] > 0 else change_cost)
        stay = prev - max(gain[t], 0.0) * 0.5                           # onset przemilczany kosztuje
        go = enter > stay
        go[sil] = prev[best] - change_cost * 0.5 > prev[sil]
        score[t] = np.where(go, enter, stay) + logp[t]
        score[t, sil] = max(prev[best] - change_cost * 0.5, prev[sil]) + logp[t, sil]
        back[t] = np.where(go, best, np.arange(s_n))
        new[t] = go
        new[t, sil] = False
    s = int(np.argmax(score[-1]))
    path = np.empty(t_n, int)
    starts = np.zeros(t_n, bool)
    for t in range(t_n - 1, -1, -1):
        path[t] = s
        starts[t] = new[t, s]
        s = int(back[t, s])
    notes = []
    edges = np.flatnonzero(starts | (np.diff(path, prepend=-1) != 0))
    for a, b in zip(edges, [*edges[1:], t_n]):
        p = path[a]
        if p == sil or (b - a) / FPS < min_note:
            continue
        k = int(np.clip(a, 1, t_n - 2))
        num, den = on[k + 1] - on[k - 1], 2 * (2 * on[k] - on[k - 1] - on[k + 1])
        sub = float(np.clip(num / den, -0.5, 0.5)) if den > 1e-3 and peak[k] and k == a else 0.0
        w = slice(max(0, a - 1), a + 2)
        tech = pred["tech"][w].mean(0)
        dead = starts[a] and (b - a) / FPS < 0.25 and _is_dead(pred, on, a)
        tech = np.where(np.arange(len(tech)) == DEAD, float(dead), tech * (not dead))
        notes.append({"start": (a + sub) / FPS, "end": b / FPS, "pitch": int(p) + PITCH_LO,
                      "onset": float(on[a]), "confidence": float(np.exp(logp[a:b, p]).mean()),
                      "tech": int(np.argmax(tech)), "tech_p": tech})
    return _add_dead_notes(notes, pred, on, peak, threshold)


def _add_dead_notes(notes, pred, on, peak, threshold):
    """Martwe nuty (x) nie mają wysokości, więc ścieżka je pomija: ataki uznane za martwe, przy których nie
    zaczyna się żadna nuta. `pitch` bierzemy z poprzedniej nuty — tam zwykle leży ręka."""
    voiced = [n for n in notes if n["tech"] != DEAD]
    starts = np.array([n["start"] for n in voiced])
    out = list(voiced)
    for t in np.flatnonzero(peak & (on > threshold)):
        if (len(starts) and np.min(np.abs(starts - t / FPS)) < 0.05) or not _is_dead(pred, on, int(t)):
            continue
        k = max(0, int(np.searchsorted(starts, t / FPS)) - 1)
        out.append({"start": t / FPS, "end": t / FPS + 0.06, "pitch": voiced[k]["pitch"] if voiced else 28,
                    "onset": float(on[t]), "confidence": 1.0, "tech": DEAD, "tech_p": np.eye(len(TECHS))[DEAD]})
    return sorted(out, key=lambda n: n["start"])
