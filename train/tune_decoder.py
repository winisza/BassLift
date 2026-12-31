"""Ustawienia dekodera BassNet dobrane na walidacji (nigdy na BabySlakh, IDMT ani filo_test).

    python train/tune_decoder.py eval/data/train/run1/last.pt
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data  # noqa: E402
from basslift import bassnet  # noqa: E402
from train import f1  # noqa: E402

SETS = {"filo_val": 60, "slakh_val": 60, "sep_val": 60, "synth_test": 40}


def main(weights):
    net = bassnet.load(Path(weights))
    items = []
    for name, seconds in SETS.items():
        for f in sorted((Path("eval/data/train") / name).glob("*.npz"))[:12]:
            y, _, notes = data.load(f)
            a = 30.0 if len(y) > 100 * bassnet.SR else 0.0
            y = np.asarray(y[int(a * bassnet.SR):int((a + seconds) * bassnet.SR)], np.float32) / 32768
            ref = notes[(notes[:, 0] >= a) & (notes[:, 0] < a + len(y) / bassnet.SR - .05) & (notes[:, 3] != bassnet.DEAD)].copy()
            ref[:, 0] -= a
            if len(ref) >= 8:
                items.append((name, bassnet.predict(y, net), ref))
    rows = []
    for thr, cost, conf in itertools.product((.4, .5, .6, .7), (3.0, 5.0, 8.0), (0.0, .4, .5, .6)):
        per = {}
        for name, pred, ref in items:
            est = [n for n in bassnet.decode(pred, thr, cost) if n["tech"] != bassnet.DEAD
                   and n["confidence"] * (.5 + .5 * n["onset"]) >= conf]
            per.setdefault(name, []).append(f1(ref, est))
        means = {k: float(np.mean(v)) for k, v in per.items()}
        rows.append((np.mean(list(means.values())), thr, cost, conf, means))
    for score, thr, cost, conf, means in sorted(rows, key=lambda r: -r[0])[:10]:
        print(f"{score:.4f} próg {thr} zmiana {cost} pewność {conf}  " + "  ".join(f"{k} {v:.3f}" for k, v in means.items()))


if __name__ == "__main__":
    main(sys.argv[1])
