"""Strumień slakh2100_yourmt3_16k.tar.gz z stdin: zapisuje bas (flac 16k), jego MIDI, all_src.mid, metadata, miks."""
import sys, tarfile, io, os, json, time, yaml
from pathlib import Path
import numpy as np, soundfile as sf
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
tar = tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz", bufsize=1 << 20)
names = open(out / "names.txt", "a"); cur = None; buf = {}
def flush(key, buf):
    if not key: return
    meta = next((v for k, v in buf.items() if k.endswith("metadata.yaml")), None)
    d = out / key.replace("/", "__"); d.mkdir(exist_ok=True)
    if meta is None:
        (d / "INCOMPLETE").write_text("\n".join(buf)); return
    m = yaml.safe_load(meta); (d / "metadata.yaml").write_bytes(meta)
    bass = [k for k, v in m["stems"].items() if v.get("inst_class") == "Bass"]
    for rel, data in buf.items():
        b = os.path.basename(rel); s = b.rsplit(".", 1)[0]
        if rel.endswith("all_src.mid"): (d / b).write_bytes(data)
        elif s in bass and rel.endswith(".mid"): (d / f"midi_{b}").write_bytes(data)
        elif (s in bass or s == "mix") and b.endswith((".wav", ".flac")):
            y, sr = sf.read(io.BytesIO(data), dtype="int16")
            sf.write(d / (f"bass_{s}.flac" if s in bass else "mix.flac"), y, sr)
    (d / "DONE").write_text(" ".join(bass))
for m in tar:
    names.write(m.name + "\n"); names.flush()
    if not m.isfile(): continue
    p = m.name.split("/"); i = next((i for i, x in enumerate(p) if x.startswith("Track")), None)
    if i is None: continue
    key = "/".join(p[i-1:i+1])
    if key != cur: flush(cur, buf); cur, buf = key, {}
    buf["/".join(p[i+1:])] = tar.extractfile(m).read()
flush(cur, buf)
