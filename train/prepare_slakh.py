"""Slakh2100 (CC BY 4.0, wersja 16 kHz dla YourMT3) -> npz jak w synth.py.

    curl -L https://zenodo.org/api/records/7717249/files/slakh2100_yourmt3_16k.tar.gz/content | \\
        python train/stream_slakh.py eval/data/_dl/slakh16
    python train/prepare_slakh.py eval/data/_dl/slakh16 eval/data/train

Track00001–00020 to BabySlakh, czyli zestaw testowy — nigdy nie trafiają do uczenia.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def octave_shift(y, notes):
    """MIDI basu w Slakhu bywa zapisane oktawę wyżej, niż brzmi — mierzymy, zamiast zakładać."""
    import librosa
    dev = []
    long = [n for n in notes if n[1] - n[0] > .2]
    for s, e, p, *_ in long[::max(1, len(long) // 40)]:
        seg = y[int((s + .05) * 16000):int(min(e, s + .4) * 16000)]
        if len(seg) < 2400 or np.max(np.abs(seg)) < 1e-3:
            continue
        f = librosa.yin(seg, fmin=24, fmax=500, sr=16000, frame_length=min(2048, len(seg)))
        dev.append(np.median(librosa.hz_to_midi(f)) - p)
    if len(dev) < 8:
        return None
    dev = np.array(dev)
    shares = {k: np.mean(np.abs(dev - k) < .7) for k in (0, -12, -24)}
    best = max(shares, key=shares.get)
    return best if shares[best] > .7 else None


def main(root, out):
    import pretty_midi
    out = Path(out)
    for d in sorted(Path(root).glob("*__Track*")):
        num = int(d.name[-5:])
        if num <= 20 or not (d / "DONE").exists() or not list(d.glob("bass_*.flac")):
            continue
        target = out / ("slakh_val" if num % 40 == 0 else "slakh_train") / f"{d.name}.npz"
        if target.exists():
            continue
        parts, notes = [], []
        for f in d.glob("bass_*.flac"):
            y, _ = sf.read(f, dtype="float32")
            m = d / f"midi_{f.stem[5:]}.mid"
            if not m.exists() or np.max(np.abs(y)) < 1e-3:
                continue
            ns = [[n.start, n.end, n.pitch, -1, -1, -1] for i in pretty_midi.PrettyMIDI(str(m)).instruments for n in i.notes]
            shift = octave_shift(y, ns)
            if shift is None:
                break
            parts.append(y)
            notes += [[a, b, p + shift, *r] for a, b, p, *r in ns]
        else:
            if not parts or len(notes) < 30 or not (d / "mix.flac").exists():
                continue
            n = min(map(len, parts))
            bass = sum(p[:n] for p in parts)
            mix, _ = sf.read(d / "mix.flac", dtype="float32")
            n = min(n, len(mix))
            q = lambda a, g: np.clip(a * g, -32768, 32767).astype(np.int16)
            back = mix[:n] - bass[:n]
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, bass=q(bass[:n], 30000 / np.max(np.abs(bass))), back=q(back, 30000 / (np.max(np.abs(back)) + 1e-6)),
                     notes=np.array(sorted(notes), np.float32), info=json.dumps({"source": "slakh", "track": d.name}))
            print(target.name, "nuty", len(notes), "przesunięcie", shift, flush=True)
            continue
        print(d.name, "pominięty: MIDI nie zgadza się z dźwiękiem", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
