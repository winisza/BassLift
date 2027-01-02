"""Biblioteka utworów: separacja i analiza zapamiętane na dysku po sumie SHA-256 pliku.

Ponowne otwarcie tego samego nagrania (z listy albo przez ponowne wgranie) pomija separację
i analizę — zostaje tylko szybki zapis tabulatury. Każdy utwór to katalog:

    <id>/meta.json              nazwa pliku, tytuł nadany przez użytkownika (`title`), czasy,
                                ostatnie ustawienia, podsumowanie wyniku
    <id>/original.<rozszerzenie>  nagranie (odtwarzacz: „Oryginał”)
    <id>/<model>/bass.flac      bas; backing.flac — podkład bez basu;
                                source.flac — źródło transkrypcji, tylko gdy inne niż bas
    <id>/<model>/analysis.pkl   analizy per silnik (beaty, tor wysokości, onsety), sr, fallback

FLAC zamiast WAV: połowa miejsca, bez strat. Rozmiar biblioteki jest ograniczony — po zapisie
znikają utwory otwierane najdawniej. Analizy to pickle naszych klas: gdy po aktualizacji nie da
się ich wczytać, liczymy je od nowa ze stemów (bez separacji).
"""
import hashlib
import json
import logging
import os
import pickle
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("basslift")

FORMAT = 1
DEFAULT_LIMIT_GB = 3.0
ID_LEN = 24  # znaki szesnastkowe SHA-256 (96 bitów)


def default_dir() -> Path:
    """~/Library/Application Support/BassLift/library (macOS); BASSLIFT_LIBRARY_DIR nadpisuje."""
    if os.environ.get("BASSLIFT_LIBRARY_DIR"):
        return Path(os.environ["BASSLIFT_LIBRARY_DIR"])
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "BassLift" / "library"
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home())) / "BassLift" / "library"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "basslift" / "library"


def file_id(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:ID_LEN]


def _write_json(path: Path, data: Dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")  # Windows: domyślnie strona kodowa
    os.replace(tmp, path)


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _read_audio(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.T.copy(), sr  # kanały pierwsze, jak w separacji


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)  # katalog powstaje przy pierwszym zapisie
        self._lock = threading.RLock()

    # ── ścieżki ──────────────────────────────────
    def _dir(self, entry_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{%d}" % ID_LEN, entry_id or ""):
            raise KeyError(entry_id)
        return self.root / entry_id

    @staticmethod
    def _model_dir(entry: Path, model: str) -> Path:
        return entry / re.sub(r"[^A-Za-z0-9_.-]", "_", model)

    # ── odczyt ───────────────────────────────────
    def meta(self, entry_id: str) -> Optional[Dict]:
        try:
            return json.loads((self._dir(entry_id) / "meta.json").read_text(encoding="utf-8"))
        except (KeyError, OSError, ValueError):
            return None

    def has(self, entry_id: str, model: str) -> bool:
        """Czy są stemy tego modelu (analysis.pkl zapisujemy na końcu — znak, że wpis jest pełny)."""
        try:
            return (self._model_dir(self._dir(entry_id), model) / "analysis.pkl").exists()
        except KeyError:
            return False

    def original(self, entry_id: str) -> Optional[Path]:
        meta = self.meta(entry_id)
        path = self._dir(entry_id) / f"original{meta['suffix']}" if meta else None
        return path if path and path.exists() else None

    def entries(self) -> List[Dict]:
        """Utwory od ostatnio otwieranego, z rozmiarem na dysku."""
        with self._lock:
            out = []
            for d in self.root.glob("*/meta.json") if self.root.exists() else []:
                meta = self.meta(d.parent.name)
                if meta:
                    out.append({**meta, "size": _dir_size(d.parent)})
            return sorted(out, key=lambda m: m.get("opened", 0), reverse=True)

    def stems(self, entry_id: str, model: str):
        """(bas, podkład, źródło transkrypcji, sr) jako float32, kanały pierwsze."""
        md = self._model_dir(self._dir(entry_id), model)
        bass, sr = _read_audio(md / "bass.flac")
        backing, _ = _read_audio(md / "backing.flac")
        source = _read_audio(md / "source.flac")[0] if (md / "source.flac").exists() else bass
        return bass, backing, source, sr

    def analyses(self, entry_id: str, model: str) -> Tuple[Dict, bool]:
        """(silnik -> Analysis, fallback). Pusty słownik, gdy zapis jest z innej wersji."""
        try:
            with open(self._model_dir(self._dir(entry_id), model) / "analysis.pkl", "rb") as f:
                saved = pickle.load(f)
            if saved.get("format") == FORMAT:
                return saved["analyses"], saved["fallback"]
        except Exception as e:  # inna wersja klas, uszkodzony plik — policzymy od nowa
            log.warning("  Biblioteka: nie wczytano analizy %s (%s) — liczę od nowa", entry_id, e)
        return {}, False

    # ── zapis ────────────────────────────────────
    def store(self, entry_id: str, name: str, src: Path, model: str, sr: int, bass: np.ndarray,
              backing: np.ndarray, source: Optional[np.ndarray], analyses: Dict, fallback: bool):
        """Zapisuje nagranie, stemy i analizy (source tylko, gdy transkrypcja szła z innego
        sygnału niż bas). Potem przycina bibliotekę do limitu."""
        with self._lock:
            entry = self._dir(entry_id)
            try:
                self._store(entry, entry_id, name, src, model, sr, bass, backing, source, analyses, fallback)
            except Exception:  # np. pełny dysk: niepełny wpis nie byłby widoczny ani liczony do limitu
                if not (entry / "meta.json").exists():
                    shutil.rmtree(entry, ignore_errors=True)
                raise
            self._evict(keep=entry_id)

    def _store(self, entry: Path, entry_id: str, name: str, src: Path, model: str, sr: int,
               bass: np.ndarray, backing: np.ndarray, source: Optional[np.ndarray], analyses: Dict,
               fallback: bool):
        from .separation import save_wav
        entry.mkdir(parents=True, exist_ok=True)
        original = entry / f"original{src.suffix.lower()}"
        if not original.exists():
            shutil.copyfile(src, original)
        md = self._model_dir(entry, model)
        tmp = md.with_name(md.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        save_wav(tmp / "bass.flac", bass, sr)
        save_wav(tmp / "backing.flac", backing, sr)
        if source is not None:
            save_wav(tmp / "source.flac", source, sr)
        self._write_analyses(tmp, analyses, fallback)
        shutil.rmtree(md, ignore_errors=True)
        os.replace(tmp, md)
        now = time.time()
        meta = self.meta(entry_id) or {"id": entry_id, "added": now}
        meta.update(name=name or meta.get("name") or "audio", suffix=original.suffix, opened=now)
        _write_json(entry / "meta.json", meta)

    def add_analysis(self, entry_id: str, model: str, engine: str, analysis):
        with self._lock:
            if not self.has(entry_id, model):
                return
            saved, fallback = self.analyses(entry_id, model)
            self._write_analyses(self._model_dir(self._dir(entry_id), model),
                                 {**saved, engine: analysis}, fallback)

    @staticmethod
    def _write_analyses(md: Path, analyses: Dict, fallback: bool):
        tmp = md / "analysis.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"format": FORMAT, "analyses": analyses, "fallback": fallback}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, md / "analysis.pkl")

    def note(self, entry_id: str, settings: Dict, summary: Dict):
        """Ostatnie ustawienia i wynik utworu (lista, ponowne otwarcie); odświeża czas otwarcia."""
        with self._lock:
            meta = self.meta(entry_id)
            if meta:
                meta.update(settings=settings, summary=summary, opened=time.time())
                _write_json(self._dir(entry_id) / "meta.json", meta)

    def rename(self, entry_id: str, title: str) -> Optional[Dict]:
        """Tytuł nadany przez użytkownika; nazwa pliku (`name`) zostaje. None, gdy utworu nie ma."""
        with self._lock:
            meta = self.meta(entry_id)
            if meta:
                meta["title"] = title
                _write_json(self._dir(entry_id) / "meta.json", meta)
            return meta

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            entry = self._dir(entry_id)
            if not entry.exists():
                return False
            shutil.rmtree(entry)
            return True

    # ── limit miejsca ────────────────────────────
    def limit_bytes(self) -> int:
        try:
            gb = float(json.loads((self.root / "settings.json").read_text(encoding="utf-8"))["limit_gb"])
        except (OSError, ValueError, KeyError, TypeError):
            gb = DEFAULT_LIMIT_GB
        return int(gb * 1024 ** 3)

    def set_limit(self, gb: float):
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            _write_json(self.root / "settings.json", {"limit_gb": gb})
            self._evict()

    def _evict(self, keep: Optional[str] = None):
        """Usuwa najdawniej otwierane utwory ponad limit (`keep` — właśnie zapisany — zostaje)."""
        entries, limit = self.entries(), self.limit_bytes()
        total = sum(e["size"] for e in entries)
        for e in reversed(entries):
            if total <= limit:
                break
            if e["id"] != keep:
                log.info("  Biblioteka: limit %.1f GB — usuwam %s", limit / 1024 ** 3, e.get("name"))
                shutil.rmtree(self.root / e["id"], ignore_errors=True)
                total -= e["size"]
