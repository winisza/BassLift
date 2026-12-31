"""Losowe wycinki do uczenia: transpozycja, odstrojenie, EQ, przecieki i dziury jak po separacji."""
import os
from pathlib import Path

import numpy as np
import torch

from basslift.bassnet import DEAD, FPS, HOP, N_PITCH, PITCH_LO, SR

SIL = N_PITCH


class Songs:
    """Katalog plików npz (synth.py, prepare_*.py). Zbiory bez podkładu dostają podkład z syntetyku."""

    def __init__(self, root: Path, names, weights):
        self.sets, self.w = [], []
        for name, w in zip(names, weights):
            files = sorted((Path(root) / name).glob("*.npz"))
            if files:
                self.sets.append(files)
                self.w.append(w)
        self.w = np.array(self.w) / sum(self.w)

    def pick(self, rng):
        return self.sets[rng.choice(len(self.sets), p=self.w)]


def load(path):
    """Cały utwór. Obok npz powstaje raz kopia .npy: z niej crop() czyta z dysku tylko swój wycinek
    (zbiór ma kilkanaście GB — czytanie całych plików zajmowało więcej czasu niż samo uczenie)."""
    flat = path.with_suffix(".npy")
    d = np.load(path)
    if not flat.exists():
        parts = [d["bass"]] + ([d["back"]] if "back" in d.files else [])
        n = min(map(len, parts))
        np.save(flat, np.stack([p[:n] for p in parts]))
    x = np.load(flat, mmap_mode="r")
    return x[0], (x[1] if len(x) > 1 else None), d["notes"]


def crop(rng, songs: Songs, seconds: float):
    """-> (bas, podkład, nuty w oknie) po transpozycji przez przepróbkowanie."""
    files = songs.pick(rng)
    bass, back, notes = load(files[rng.integers(len(files))])
    ratio = 2 ** ((int(rng.integers(-4, 5)) + np.clip(rng.normal(0, .1), -.3, .3)) / 12)
    n = int(seconds * SR)
    need = int(n * ratio) + 2
    a = int(rng.integers(0, max(1, len(bass) - need)))
    if back is None:
        other = [s for s in songs.sets if "synth" in str(s[0]) or "slakh" in str(s[0])]
        s = other[rng.integers(len(other))] if other else None
        back = load(s[rng.integers(len(s))])[1] if s else np.zeros(need, np.int16)
    pos = np.arange(n) * ratio
    get = lambda x, a: np.interp(pos, np.arange(need), np.pad(x[a:a + need], (0, max(0, need - len(x[a:a + need]))))).astype(np.float32) / 32768
    y = get(bass, a)
    k = get(back, int(rng.integers(0, max(1, len(back) - need))) if len(back) != len(bass) else a)
    t0 = a / SR
    ns = notes[(notes[:, 1] > t0) & (notes[:, 0] < t0 + need / SR)].copy()
    ns[:, :2] = (ns[:, :2] - t0) / ratio
    ns[:, 2] += np.round(12 * np.log2(ratio))
    return y, k, ns


def targets(notes, frames):
    """-> pitch [T] (-1 = pomijane), onset [T] (miękki), tech [T] (-1 = pomijane, -2 = technika nieznana,
    ale nuta ma wysokość, więc nie jest martwa)"""
    pitch = np.full(frames, SIL, np.int64)
    onset = np.zeros(frames, np.float32)
    tech = np.full(frames, -1, np.int64)
    ns = notes[np.argsort(notes[:, 0])]
    for i, (s, e, p, k, *_) in enumerate(ns):
        if i + 1 < len(ns):
            e = min(e, ns[i + 1, 0])
        a, b = s * FPS, e * FPS
        ia, ib = int(round(a)), int(round(b))
        q = int(p) - PITCH_LO
        if k != DEAD and 0 <= q < N_PITCH:
            pitch[max(0, ia):max(0, ib)] = q
            pitch[max(0, ib - 1):max(0, ib + 3)] = -1     # koniec nuty: granica umowna
        if 0 <= ia < frames:
            pitch[ia:ia + 1] = -1
            for j in range(ia - 2, ia + 3):
                if 0 <= j < frames:
                    onset[j] = max(onset[j], max(0.0, 1 - abs(j - a) / 1.6))
                    tech[j] = int(k) if k >= 0 else -2
    return pitch, onset, tech


def leak(y, k, gen: np.random.Generator):
    """Bas po separacji: maska Wienera z miksu (dziury tam, gdzie podkład jest głośniejszy) + resztki podkładu."""
    r = gen.random()
    if r < .25:
        return y
    lvl = lambda x: x.pow(2).mean().sqrt() + 1e-5
    k = k * (lvl(y) / lvl(k)) * 10 ** (gen.uniform(-6, 12) / 20)
    if r < .4:
        return y + k * 10 ** (gen.uniform(-45, -18) / 20)
    if r < .58:     # separacja bierze inny niski instrument za bas: słyszalny, ale cichszy i ciemniejszy
        f = torch.fft.rfft(k)
        hz = torch.linspace(0, SR / 2, len(f))
        low = torch.fft.irfft(f / (1 + (hz / gen.uniform(120, 500)) ** 4), n=len(k))
        k = low * (lvl(y) / lvl(low)) * 10 ** (gen.uniform(-26, -5) / 20)
        return y + k
    win = torch.hann_window(1024)
    st = lambda x: torch.stft(x, 1024, 256, window=win, return_complex=True)
    Y, K = st(y), st(k)
    p = gen.uniform(1.0, 2.2)
    my, mk = Y.abs() ** p, K.abs() ** p
    mask = my / (my + mk * gen.uniform(.2, 2) + 1e-9)
    noise = torch.nn.functional.interpolate(torch.randn(1, 1, 18, 32) * gen.uniform(0, .25), size=mask.shape,
                                            mode="bilinear")[0, 0]
    mask = (mask + noise).clamp(10 ** (gen.uniform(-60, -22) / 20), 1)
    return torch.istft((Y + K) * mask, 1024, 256, window=win, length=len(y))


def color(y, gen):
    """Gładki losowy EQ, szum i głośność — żeby sieć nie uczyła się brzmienia konkretnych nagrań."""
    if gen.random() < .7:
        n = len(y)
        f = torch.fft.rfft(y)
        pts = torch.tensor(gen.normal(0, gen.uniform(1, 6), 9), dtype=torch.float32)
        x = torch.log2(torch.linspace(0, SR / 2, len(f)).clamp(min=30) / 30) / 8.06 * 8
        lo = x.floor().clamp(0, 7).long()
        db = pts[lo] + (pts[lo + 1] - pts[lo]) * (x - lo)
        y = torch.fft.irfft(f * 10 ** (db / 20), n=n)
    if gen.random() < .5:
        y = y + torch.randn_like(y) * y.abs().max() * 10 ** (gen.uniform(-75, -38) / 20)
    return y


class Crops(torch.utils.data.IterableDataset):
    def __init__(self, songs, seconds, seed):
        self.songs, self.seconds, self.seed = songs, seconds, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        if info and os.environ.get("LOADER_CORE"):       # osobny rdzeń: nie przeszkadza wątkom uczenia
            os.sched_setaffinity(0, {int(os.environ["LOADER_CORE"])})
        torch.set_num_threads(1)
        s = [self.seed, info.id if info else 0]
        rng = np.random.default_rng(s)
        torch.manual_seed(int(rng.integers(1 << 31)))
        frames = 1 + int(self.seconds * SR) // HOP
        while True:
            y, k, ns = crop(rng, self.songs, self.seconds)
            if np.max(np.abs(y)) < 1e-3:
                continue
            x = color(leak(torch.from_numpy(y), torch.from_numpy(k), rng), rng)
            rms = x[:len(x) // 1600 * 1600].reshape(-1, 1600).pow(2).mean(1).sqrt()
            x = x * (.1 / (torch.quantile(rms, .9) + 1e-6)) * 10 ** (rng.uniform(-6, 4) / 20)
            yield (x, *map(torch.from_numpy, targets(ns, frames)))
