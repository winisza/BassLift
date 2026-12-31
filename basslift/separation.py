"""Separacja źródeł w procesie serwera (modele ładowane raz i trzymane w pamięci).

Domyślnie BS-RoFormer SW (6 ścieżek, przez audio-separator): na BabySlakh F1 nut
0.715 wobec 0.585 dla htdemucs, bliżej górnej granicy z czystym basem (0.761), i bez
utworów, na których Demucs „gubił” bas. Kosztem ~6× dłuższej separacji i modelu
~700 MB pobieranego przy pierwszym użyciu. Demucs zostaje jako szybka opcja
i jako zapas, gdy audio-separator nie jest zainstalowany.
"""
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

log = logging.getLogger("basslift")

ROFORMER_MODELS = {"bs_roformer_sw": "BS-Roformer-SW.ckpt"}
# ścieżka aplikacji -> ścieżki modelu, z których się składa
ROFORMER_PARTS = {"bass": ("bass",), "drums": ("drums",), "vocals": ("vocals",),
                  "other": ("other", "guitar", "piano")}
DEFAULT_MODEL = "bs_roformer_sw"
MODEL_DIR = Path(os.environ.get("BASSLIFT_MODEL_DIR", Path.home() / ".cache" / "basslift" / "models"))

_separators: Dict[str, object] = {}
_lock = threading.Lock()  # jeden model na GPU naraz — kolejne zadania czekają


def torch_device() -> str:
    """cuda > mps > cpu; BASSLIFT_DEVICE=cpu wymusza CPU (np. przy małej ilości RAM)."""
    import torch
    forced = os.environ.get("BASSLIFT_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_gpu_memory():
    """Oddaje systemowi pamięć z cache alokatora GPU (na Apple Silicon to wspólny RAM)."""
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ────────────────────────────────────────────────
# Wybór modelu
# ────────────────────────────────────────────────
_roformer_ok: Optional[bool] = None


def roformer_available() -> bool:
    """Pełny import (nie tylko pakietu): audio-separator ma zależności, których nie deklaruje."""
    global _roformer_ok
    if _roformer_ok is None:
        try:
            from audio_separator.separator import Separator  # noqa: F401
            _roformer_ok = True
        except ImportError as e:
            log.warning("  audio-separator nie działa: %s", e)
            _roformer_ok = False
    return _roformer_ok


def effective_model(model: str) -> str:
    """Model, którego naprawdę użyjemy (RoFormer -> htdemucs, gdy brak audio-separator)."""
    if model in ROFORMER_MODELS and not roformer_available():
        log.warning("  audio-separator niedostępny — separacja przez htdemucs "
                    "(pip install audio-separator onnxruntime imageio-ffmpeg)")
        return "htdemucs"
    return model


def needs_download(model: str) -> bool:
    return model in ROFORMER_MODELS and not (MODEL_DIR / ROFORMER_MODELS[model]).exists()


def separate(path: Path, model: str = DEFAULT_MODEL,
             progress: Optional[Callable[[float], None]] = None, target: Optional[str] = None):
    """Rozdziela plik na ścieżki. Zwraca (samplerate, {"bass"|"drums"|"other"|"vocals": [kanały, próbki]}).
    `target` = potrzebna jest tylko ta ścieżka: RoFormer liczy wtedy tylko ją i zwraca
    {target, "rest"}; gdyby bas wyszedł prawie pusty, liczy wszystkie (źródło awaryjne)."""
    model = effective_model(model)
    with _lock, _readable(Path(path)) as src:
        try:
            if model in ROFORMER_MODELS:
                sr, stems = _separate_roformer(src, ROFORMER_MODELS[model], progress, target)
                if target == "bass" and bass_lost(stems):
                    sr, stems = _separate_roformer(src, ROFORMER_MODELS[model], progress, None)
                return sr, stems
            return _separate_demucs(src, model, progress)
        finally:
            free_gpu_memory()


# ────────────────────────────────────────────────
# Demucs
# ────────────────────────────────────────────────
def _separate_demucs(path: Path, model: str, progress):
    from demucs.api import Separator
    if model not in _separators:
        log.info("  Ładuję model Demucs %s (%s)", model, torch_device())
        _separators[model] = Separator(model=model, device=torch_device())
    sep = _separators[model]

    def on_chunk(info):
        if progress and info.get("state") == "end":
            done = info["segment_offset"] / max(info["audio_length"], 1)
            bag = info.get("models", 1)
            progress(min(1.0, (info["model_idx_in_bag"] + min(done, 1.0)) / bag))

    sep.update_parameter(callback=on_chunk if progress else None)
    _, stems = sep.separate_audio_file(path)
    return sep.samplerate, {name: wav.cpu().numpy() for name, wav in stems.items()}


# ────────────────────────────────────────────────
# BS-RoFormer (audio-separator)
# ────────────────────────────────────────────────
def _ensure_ffmpeg():
    """audio-separator i odczyt m4a/aac wymagają `ffmpeg` w PATH — bierzemy statyczną binarkę
    z imageio-ffmpeg, bez instalowania czegokolwiek w systemie."""
    if shutil.which("ffmpeg"):
        return
    import imageio_ffmpeg
    exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    bin_dir = MODEL_DIR.parent / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    link = bin_dir / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if not link.exists():
        if sys.platform == "win32":
            shutil.copy2(exe, link)  # dowiązania na Windows wymagają uprawnień administratora
        else:
            link.symlink_to(exe)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


@contextmanager
def _readable(path: Path):
    """Plik, który przeczytają oba modele. m4a/aac nie zna libsndfile (a librosa od 1.0 nie sięga już sama
    po ffmpeg), więc takie nagrania zamieniamy na czas separacji na WAV."""
    import soundfile as sf
    try:
        sf.info(str(path))
        known = True
    except sf.LibsndfileError:
        known = False
    if known:
        yield path
        return
    _ensure_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="basslift_") as tmp:
        wav = Path(tmp) / "input.wav"
        run = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:a:0",
                              "-c:a", "pcm_f32le", str(wav)], capture_output=True, text=True, errors="replace")
        if run.returncode or not wav.exists():
            raise RuntimeError("nie rozpoznano dźwięku w pliku" + (f" ({run.stderr.strip().splitlines()[-1]})"
                                                                    if run.stderr.strip() else ""))
        yield wav


ROFORMER_FADE = 1.0      # s — zakładka sąsiednich fragmentów (przejście liniowe)
ROFORMER_PEAK = 0.9      # model uczony na miksach z zapasem — głośniejsze przyciszamy na czas liczenia


@dataclass
class _Roformer:
    net: object
    stems: Tuple[str, ...]   # ścieżki, dla których wczytano estymatory masek
    chunk: int
    sr: int
    device: str
    bf16: bool


def _cpu_bf16() -> bool:
    """bf16 przyspiesza CPU tylko ze sprzętową obsługą (AMX / AVX512-BF16); emulowane jest wolniejsze."""
    import torch
    try:
        return bool(torch.cpu._is_amx_tile_supported() or torch.cpu._is_avx512_bf16_supported())
    except AttributeError:
        return False


def _roformer(filename: str, wanted: Tuple[str, ...]) -> _Roformer:
    """Model z estymatorami masek tylko dla `wanted`: każda z 6 ścieżek to ~100 MB wag, a wspólny
    transformer ma ~105 MB, więc dla samego basu w pamięci zostaje ~0,2 GB zamiast 0,7 GB."""
    loaded = _separators.get(filename)
    if loaded and set(wanted) <= set(loaded.stems):
        return loaded
    _separators.pop(filename, None)
    import torch
    from audio_separator.separator import Separator
    from audio_separator.separator.roformer.roformer_loader import RoformerLoader
    _ensure_ffmpeg()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not (MODEL_DIR / filename).exists():
        log.info("  Pobieram model %s (~700 MB, tylko za pierwszym razem)", filename)
    files = Separator(model_file_dir=str(MODEL_DIR), output_dir=tempfile.gettempdir(),
                      log_level=logging.WARNING, info_only=True)
    _, _, _, path, config_name = files.download_model_files(filename)
    config = files.load_model_data_from_yaml(config_name)
    all_stems = [s.lower() for s in config["training"]["instruments"]]
    order = tuple(s for s in all_stems if s in wanted)

    net = RoformerLoader()._create_bs_roformer({**config["model"], "num_stems": len(order)})
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    weights = weights.get("state_dict", weights.get("model", weights))
    keep = {}
    for key, value in weights.items():
        head, _, rest = key.partition(".")
        if head == "mask_estimators":
            index, _, rest = rest.partition(".")
            if all_stems[int(index)] not in order:
                continue
            key = f"mask_estimators.{order.index(all_stems[int(index)])}.{rest}"
        keep[key] = value
    net.load_state_dict(keep)
    device = torch_device()
    net.to(device).eval()
    _separators[filename] = _Roformer(
        net, order, chunk=int(config["model"]["stft_hop_length"]) * (int(config["inference"]["dim_t"]) - 1),
        sr=int(config["audio"]["sample_rate"]), device=device, bf16=device == "cpu" and _cpu_bf16())
    return _separators[filename]


def _chunk_starts(length: int, chunk: int, step: int):
    """Początki fragmentów co `step`; ostatni dosunięty do końca, żeby nie liczyć ciszy."""
    if length <= chunk:
        return [0]
    n = math.ceil((length - chunk) / step)
    return [round(i * (length - chunk) / n) for i in range(n + 1)]


def _run_roformer(m: _Roformer, mix: np.ndarray, progress) -> np.ndarray:
    """[2, próbki] -> [ścieżki, 2, próbki]. Fragmenty nachodzą na siebie tylko o ROFORMER_FADE
    (audio-separator liczył każdą próbkę dwa razy: połowa czasu bez słyszalnego zysku)."""
    import torch
    fade = int(ROFORMER_FADE * m.sr)
    n = mix.shape[1]
    starts = _chunk_starts(n, m.chunk, m.chunk - fade)
    out = np.zeros((len(m.stems), 2, n), np.float32)
    weight = np.zeros(n, np.float32)
    window = np.minimum(1.0, (np.arange(m.chunk) + 1) / fade)
    window = np.minimum(window, window[::-1]).astype(np.float32)
    with torch.inference_mode():
        for i, start in enumerate(starts):
            part = mix[:, start:start + m.chunk]
            size = part.shape[1]
            part = np.pad(part, ((0, 0), (0, m.chunk - size)))
            with torch.autocast("cpu", dtype=torch.bfloat16) if m.bf16 else nullcontext():
                est = m.net(torch.from_numpy(part).to(m.device)[None])[0]
            est = est.float().cpu().numpy().reshape(len(m.stems), 2, -1)[..., :size]
            out[..., start:start + size] += est * window[:size]
            weight[start:start + size] += window[:size]
            if progress:
                progress((i + 1) / len(starts))
    return out / weight


def _separate_roformer(path: Path, filename: str, progress, target: Optional[str]):
    """Z `target` liczy tylko tę ścieżkę, a podkład to miks minus ona (nic z miksu nie ginie)."""
    wanted = ROFORMER_PARTS[target] if target else ("bass", "drums", "other", "vocals", "guitar", "piano")
    m = _roformer(filename, wanted)
    mix = _load_audio(path, m.sr)
    gain = min(1.0, ROFORMER_PEAK / (float(np.max(np.abs(mix))) + 1e-9))
    est = _run_roformer(m, mix * gain, progress) / gain
    stems = dict(zip(m.stems, est))
    if target:
        found = sum(stems[k] for k in wanted)
        return m.sr, {target: found, "rest": mix - found}
    # gitara i fortepian to dla nas „inne” — zachowujemy układ 4 ścieżek jak w Demucs
    return m.sr, {"bass": stems["bass"], "drums": stems["drums"], "vocals": stems["vocals"],
                  "other": stems["other"] + stems["guitar"] + stems["piano"]}


def _load_audio(path: Path, sr: int) -> np.ndarray:
    """Dowolny plik -> stereo float32 [2, próbki] w `sr`."""
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=False)
    y = np.atleast_2d(y)
    return np.ascontiguousarray(np.repeat(y, 2, axis=0) if len(y) == 1 else y[:2], dtype=np.float32)


# ────────────────────────────────────────────────
# Wspólne
# ────────────────────────────────────────────────
def two_stems(stems: Dict[str, np.ndarray], target: str):
    """Ścieżka docelowa + suma pozostałych (odpowiednik `demucs --two-stems`)."""
    rest = sum(w for name, w in stems.items() if name != target)
    return stems[target], rest


LOST_BASS_RATIO = 0.15  # RMS basu / RMS miksu; udane separacje ~0.5, nieudane 0.003–0.08


def bass_lost(stems: Dict[str, np.ndarray]) -> bool:
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    return rms(stems["bass"]) / rms(sum(stems.values())) < LOST_BASS_RATIO


def bass_for_transcription(stems: Dict[str, np.ndarray], sr: int):
    """Sygnał do transkrypcji basu. Gdy separacja „zgubi” bas (htdemucs wrzucił go do
    `other` w 3/19 utworów Slakh), bierzemy dolnoprzepustową sumę bas+other —
    bez perkusji i wokalu linia basu zwykle jest tam najniższym głosem.
    Zwraca (audio, czy_użyto_awaryjnego_źródła)."""
    from scipy.signal import butter, sosfiltfilt
    bass = stems["bass"]
    if not bass_lost(stems) or "other" not in stems:
        return bass, False
    log.warning("  Separacja prawie nie wydzieliła basu — transkrybuję dolne pasmo bas+other")
    sos = butter(4, 500, fs=sr, output="sos")
    return sosfiltfilt(sos, bass + stems["other"], axis=-1).astype(np.float32), True


def save_wav(path: Path, wav: np.ndarray, sr: int):
    import soundfile as sf
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:  # jak demucs --clip-mode rescale
        wav = wav / (1.01 * peak)
    sf.write(str(path), wav.T, sr, subtype="PCM_16")
