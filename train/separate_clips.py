"""Fragmenty Slakha po prawdziwej separacji BS-RoFormer (przecieki, których symulacja nie odda) -> npz.

    python train/separate_clips.py eval/data/train 60 40     # ile fragmentów, ile sekund
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from basslift import separation  # noqa: E402

VAL = 8


def main(root, count, seconds):
    root, count, seconds = Path(root), int(count), float(seconds)
    files = sorted((root / "slakh_train").glob("*.npz")) + sorted((root / "slakh_val").glob("*.npz"))
    order = np.random.default_rng(5).permutation(len(files))
    for k, i in enumerate(order[:count]):
        f = files[i]
        out = root / ("sep_val" if k < VAL else "sep_train") / f"{f.stem}.npz"
        if out.exists():
            continue
        d = np.load(f)
        a = min(45.0, max(0.0, len(d["bass"]) / 16000 - seconds - 1))
        # w npz bas i podkład są osobno znormalizowane; w miksach bas bywa od -8 do +4 dB względem reszty
        s = slice(int(a * 16000), int((a + seconds) * 16000))
        bass, back = d["bass"][s] / 32768, d["back"][s] / 32768
        lvl = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-6
        mix = bass / lvl(bass) * 10 ** (np.random.default_rng(int(i)).uniform(-8, 4) / 20) + back / lvl(back)
        mix = (mix * 0.8 / np.max(np.abs(mix))).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            sf.write(t.name, mix, 16000)
            sr, stems = separation.separate(Path(t.name), "bs_roformer_sw", target="bass")
        import librosa
        y = librosa.resample(stems["bass"].mean(0), orig_sr=sr, target_sr=16000)
        n = d["notes"]
        n = n[(n[:, 0] >= a) & (n[:, 0] < a + seconds - .05)].copy()
        n[:, :2] -= a
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, bass=np.clip(y / (np.max(np.abs(y)) + 1e-6) * 30000, -32768, 32767).astype(np.int16), notes=n,
                 info=json.dumps({"source": "slakh+bs_roformer", "track": f.stem}))
        print(k, out.name, len(n), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
