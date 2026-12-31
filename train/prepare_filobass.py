"""FiloBass (CC BY 4.0) -> npz jak w synth.py. Podział po basistach: testowi nie występują w uczeniu.

    python train/prepare_filobass.py eval/data/_dl/filo_x/"FiloBass ISMIR Publication" eval/data/train
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

TEST_PLAYERS = {"John Goldsby", "Todd Coolman", "Ray Drummond", "Wayne Dockery", "Michael Moore",
                "Dennis Irwin", "Christian Doky", "Lynn Seaton"}


def main(root, out):
    import pretty_midi
    root, out = Path(root), Path(out)
    player = {r["title"]: r["player"] for r in csv.DictReader(open(root / "notebooks_and_scripts" / "note_data.csv"))}
    for f in sorted((root / "audio_bass_stems").glob("*.mp3")):
        name = f.stem
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                             check=True, capture_output=True).stdout
        y = np.frombuffer(raw, np.int16)
        pm = pretty_midi.PrettyMIDI(str(root / "midi_fully_aligned" / f"{name}.mid"))
        notes = np.array(sorted([n.start, n.end, n.pitch, -1, -1, -1] for i in pm.instruments for n in i.notes), np.float32)
        bars = [row[1] for row in json.load(open(root / "syncpoints" / f"{name}.json"))]
        d = out / ("filo_test" if player[name] in TEST_PLAYERS else "filo_train")
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{name}.npz", bass=y, notes=notes,
                 info=json.dumps({"source": "filobass", "player": player[name], "downbeats": bars}))
        print(d.name, name, player[name], len(notes))


if __name__ == "__main__":
    main(*sys.argv[1:])
