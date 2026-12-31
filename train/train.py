"""Uczenie BassNet na CPU (bf16) albo GPU.

    python train/train.py --root eval/data/train --hours 3 --out eval/data/train/run1
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data  # noqa: E402
from basslift import bassnet  # noqa: E402


def f1(ref, est, tol=.05):
    """F1 nut (atak ±50 ms, ta sama wysokość) bez mir_eval — szybkie dopasowanie zachłanne."""
    used, hit = set(), 0
    for r in ref:
        best = min(((abs(e["start"] - r[0]), j) for j, e in enumerate(est)
                    if j not in used and e["pitch"] == r[2] and abs(e["start"] - r[0]) <= tol), default=None)
        if best:
            used.add(best[1])
            hit += 1
    return 2 * hit / max(1, len(ref) + len(est))


def evaluate(net, root, sets, seconds=40, limit=12):
    net.eval()
    out = {}
    for name in sets:
        scores = []
        for f in sorted((Path(root) / name).glob("*.npz"))[:limit]:
            bass, _, notes = data.load(f)
            a = 20.0 if len(bass) > 80 * bassnet.SR else 0.0
            y = bass[int(a * bassnet.SR):int((a + seconds) * bassnet.SR)].astype(np.float32) / 32768
            ref = notes[(notes[:, 0] >= a) & (notes[:, 0] < a + len(y) / bassnet.SR - .05) & (notes[:, 3] != bassnet.DEAD)].copy()
            ref[:, 0] -= a
            est = [n for n in bassnet.decode(bassnet.predict(y, net)) if n["tech"] != bassnet.DEAD]
            scores.append(f1(ref, est))
        out[name] = round(float(np.mean(scores)), 3) if scores else None
    net.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/data/train")
    ap.add_argument("--sets", default="synth:1,filo_train:0.6,slakh_train:1.4")
    ap.add_argument("--val", default="synth_test,filo_val,slakh_val")
    ap.add_argument("--hours", type=float, default=2)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    names, weights = zip(*[(s.split(":")[0], float(s.split(":")[1])) for s in a.sets.split(",")])
    songs = data.Songs(a.root, names, weights)
    print("zbiory:", [(str(s[0].parent.name), len(s)) for s in songs.sets], flush=True)
    config = dict(ch=24, hid=224)
    net = bassnet.BassNet(**config)
    if a.init:
        net.load_state_dict(torch.load(a.init, weights_only=True)["weights"], strict=False)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3, betas=(.9, .98))
    loader = iter(torch.utils.data.DataLoader(data.Crops(songs, a.seconds, int(time.time())), a.batch, num_workers=a.workers,
                                              prefetch_factor=6 if a.workers else None))
    # rzadkie techniki (legato to ~2 % ataków) bez wag znikają w zwykłych nutach
    tech_w = torch.tensor([1.0, 2.0, 2.5, 1.5, 6.0, 4.0, 4.0])
    bf16 = bool(getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)())
    t0, total, step, avg = time.time(), a.hours * 3600, 0, None
    next_eval = 900
    while (el := time.time() - t0) < total:
        warm = min(1, step / 300)
        lr = a.lr * warm * (.02 + .98 * .5 * (1 + math.cos(math.pi * el / total)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, pitch, onset, tech = next(loader)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            p, o, k = net(x)
        p, o, k = p.float(), o.float(), k.float()
        lp = F.cross_entropy(p.transpose(1, 2), pitch, ignore_index=-1, label_smoothing=.02)
        w = 1 + 4 * onset
        lo = (F.binary_cross_entropy_with_logits(o, onset, reduction="none") * w).mean() * 4
        lt = F.cross_entropy(k.transpose(1, 2), tech.clamp(min=-1), ignore_index=-1, weight=tech_w) * .25 if (tech >= 0).any() else 0
        if (tech == -2).any():      # nagrania bez opisu technik: staccato nie może udawać martwej nuty
            p_dead = torch.softmax(k[tech == -2], -1)[:, bassnet.DEAD]
            lt = lt - torch.log((1 - p_dead).clamp(min=1e-4)).mean() * .25
        loss = lp + lo + lt
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        d = min(.998, step / (step + 20))
        for key, v in net.state_dict().items():
            ema[key] = ema[key] * d + v * (1 - d) if v.is_floating_point() else v.clone()
        vals = np.array([float(torch.as_tensor(v).detach()) for v in (lp, lo, lt)])
        avg = vals if avg is None else avg * .98 + vals * .02
        if step % 50 == 0:
            print(f"{el / 60:6.1f} min krok {step} lr {lr:.1e} wys {avg[0]:.3f} onset {avg[1]:.3f} tech {avg[2]:.3f}", flush=True)
        if el > next_eval or el + 30 > total:
            next_eval = el + 1200
            m = bassnet.BassNet(**config)
            m.load_state_dict(ema)
            torch.save({"config": config, "weights": {k: v.half() if v.is_floating_point() else v for k, v in ema.items()}}, out / "last.pt")
            print("  F1:", json.dumps(evaluate(m, a.root, a.val.split(","))), flush=True)
    m = bassnet.BassNet(**config)
    m.load_state_dict(ema)
    torch.save({"config": config, "weights": {k: v.half() if v.is_floating_point() else v for k, v in ema.items()}}, out / "last.pt")
    print("KONIEC F1:", json.dumps(evaluate(m, a.root, a.val.split(","))), flush=True)


if __name__ == "__main__":
    main()
