"""Rozpoznawanie technik gry na prawdziwym basie: IDMT-SMT-Bass, pojedyncze nuty 3 basów.

    python eval/techniques.py [--weights plik.pt] [--per-class 60]

Dane: https://zenodo.org/records/7188892 (CC BY-NC-ND 4.0, tylko test) rozpakowane do eval/data/idmt_smt/.
Nazwa pliku: BS_<bas>_EQ_<eq>_<palce>_<technika>_<struna>_<próg>.wav.
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from basslift import bassnet  # noqa: E402

DATA = ROOT / "eval" / "data" / "idmt_smt"
# katalog -> (co to jest, które etykiety modelu uznajemy za dobre)
CLASSES = {"PS/FS": ("palce", {"normal"}), "PS/PK": ("kostka", {"normal"}), "PS/MU": ("palm mute", {"normal"}),
           "PS/ST": ("slap: kciuk", {"slap"}), "PS/SP": ("slap: szarpnięcie", {"pop"}),
           "ES/DN": ("martwa nuta", {"dead"}), "ES/HA": ("flażolet", {"harmonic"}), "ES/VI": ("wibrato", {"normal"}),
           "ES/BE": ("podciągnięcie", {"normal"}), "ES/SLU": ("slide w górę", {"slide"}), "ES/SLD": ("slide w dół", {"slide"})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--per-class", type=int, default=60)
    a = ap.parse_args()
    net = bassnet.load(a.weights) if a.weights else bassnet.load()
    rng = np.random.default_rng(0)
    print(f"{'technika':20s}{'nut':>5s}{'wykryte':>9s}{'wysokość':>10s}{'technika':>10s}   rozpoznane jako")
    for folder, (label, good) in CLASSES.items():
        files = sorted((DATA / folder).rglob("*.wav"))
        files = [files[i] for i in rng.permutation(len(files))[:a.per_class]]
        seen, hit = Counter(), defaultdict(list)
        for f in files:
            y, sr = sf.read(f, dtype="float32", always_2d=True)
            y = resample_poly(y.mean(1), 160, 441) if sr == 44100 else y.mean(1)
            y = np.concatenate([np.zeros(8000, np.float32), y[:24000], np.zeros(8000, np.float32)]).astype(np.float32)
            y += np.random.default_rng(1).normal(0, 1e-5, len(y)).astype(np.float32)
            parts = f.stem.split("_")
            string, fret = int(parts[-2]), int(parts[-1])
            true = [28, 33, 38, 43][string - 1] + fret
            notes = bassnet.decode(bassnet.predict(y, net))
            hit["found"].append(bool(notes))
            if not notes:
                continue
            # slide i podciągnięcie to dwie wysokości na jednej strunie: liczy się każda nuta po pierwszej
            techs = [bassnet.TECHS[n["tech"]] for n in notes]
            main_tech = next((t for t in techs if t in good), techs[0])
            seen[main_tech] += 1
            hit["tech"].append(main_tech in good)
            hit["pitch"].append(any(n["pitch"] == true for n in notes))
        mean = lambda k: f"{np.mean(hit[k]):.0%}" if hit[k] else "–"
        print(f"{label:20s}{len(files):5d}{mean('found'):>9s}{mean('pitch'):>10s}{mean('tech'):>10s}   {dict(seen.most_common(4))}")


if __name__ == "__main__":
    main()
