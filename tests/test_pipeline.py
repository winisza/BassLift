"""Testy rytmu, segmentacji i zapisu nut — bez modeli i bez audio (szybkie, lekkie)."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basslift import notation, rhythm, transcribe as tr  # noqa: E402


def make_grid(offset=0.43, period=0.5, n=40, bpb=4, first_downbeat=0, duration=None):
    beats = offset + period * np.arange(n)
    downbeats = beats[first_downbeat::bpb]
    return rhythm.build_grid(beats, downbeats, duration or beats[-1] + 1)


def note(start, end, pitch, conf=0.9):
    return {"start": start, "end": end, "pitch": pitch, "velocity": 90, "confidence": conf}


# ── rytm ─────────────────────────────────────────
def test_grid_follows_offset_and_meter():
    g = make_grid(offset=0.43, bpb=3)
    assert g.beats_per_bar == 3
    assert g.bpm == 120.0
    assert g.to_beats(0.43) % 3 == 0  # pierwszy beat to „raz”, niezależnie od ciszy przed nim
    q = rhythm.quantize([note(0.43, 0.6, 28)], g, "16")
    assert q[0]["beat"] == 0.0 and abs(g.to_seconds(0) - 0.43) < 1e-9


def test_pickup_bar_starts_before_first_downbeat():
    g = make_grid(offset=0.5, first_downbeat=1)  # pierwszy beat to przedtakt
    assert g.to_beats(0.5) % 4 == 3
    assert abs(g.to_seconds(4) - 1.0) < 1e-9


def test_quantize_keeps_repeated_notes_and_snaps_to_grid():
    g = make_grid(offset=0.43)
    eighth = 0.25
    notes = [note(0.43 + i * eighth + 0.012, 0.43 + (i + 1) * eighth - 0.03, 28) for i in range(8)]
    q = rhythm.quantize(notes, g, "16")
    assert [n["beat"] for n in q] == [i * 0.5 for i in range(8)]  # 8 ósemek, nic nie scalone
    assert all(abs(n["start"] - (0.43 + i * eighth)) < 1e-3 for i, n in enumerate(q))


def test_quantize_follows_tempo_change():
    beats = np.concatenate([np.arange(0, 9) * 0.5, 4.0 + np.arange(1, 9) * 0.4])  # 120 -> 150 BPM
    g = rhythm.build_grid(beats, beats[::4], 8.0)
    q = rhythm.quantize([note(0.0, 0.2, 28), note(4.0 + 6 * 0.4, 4.0 + 6.5 * 0.4, 33)], g, "16")
    assert [n["beat"] for n in q] == [0.0, 14.0]  # stała siatka 120 BPM dałaby 12.8


def test_quantize_never_returns_negative_times():
    g = make_grid(offset=0.1)  # beat ekstrapolowany przed 0 s leży na -0.4 s
    q = rhythm.quantize([note(0.0, 0.2, 28), note(0.6, 0.8, 31)], g, "16")
    assert all(n["start"] >= 0 and n["end"] > n["start"] for n in q)


def test_quantize_drops_leading_empty_bars():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(8.0, 8.4, 28)], g, "16")  # takt 5 w siatce
    assert q[0]["beat"] == 0.0 and g.to_seconds(0) == 8.0


# ── segmentacja ──────────────────────────────────
def pitch_track(segments, hop=0.01, total=3.0, latency=0.05):
    t = np.arange(0, total, hop)
    midi = np.full(len(t), np.nan)
    conf = np.zeros(len(t))
    for start, end, p in segments:
        m = (t >= start) & (t < end)
        midi[m], conf[m] = p + 0.03, 0.9
    return tr.PitchTrack(times=t, midi=midi, confidence=conf, threshold=0.3, latency=latency)


def test_segmentation_splits_repeats_and_compensates_latency():
    # tracker widzi jeden długi E1 zaczęty 40 ms za późno; onsety pokazują 4 uderzenia
    track = pitch_track([(0.54, 1.5, 28)])
    onsets = np.array([0.5, 0.75, 1.0, 1.25])
    rms_t = np.arange(0, 3, 0.0116)
    notes = tr.segment_notes(track, onsets, np.ones(4), rms_t, np.ones_like(rms_t), tuning=0.0)
    assert [round(n["start"], 2) for n in notes] == [0.5, 0.75, 1.0, 1.25]
    assert all(n["pitch"] == 28 for n in notes)


def test_tuning_offset_is_removed():
    track = pitch_track([(0.1, 1.0, 40), (1.0, 2.0, 45)])
    track.midi = track.midi + 0.3  # nagranie +33 centy
    voiced = track.confidence >= track.threshold
    assert abs(tr.estimate_tuning(track, voiced) - 0.33) < 0.01


# ── notacja ──────────────────────────────────────
@pytest.mark.parametrize("names,expected", [
    ("EADG", [28, 33, 38, 43]),
    ("DADG", [26, 33, 38, 43]),
    ("BEAD", [23, 28, 33, 38]),
    ("CGCF", [24, 31, 36, 41]),
])
def test_tuning_octaves(names, expected):
    assert notation.tuning_to_midi(list(names)) == expected


def test_fingering_stays_in_position():
    # C-D-E-F-G w piątej pozycji: nie skacze po gryfie ani na puste struny
    pos = notation.fingering([36, 38, 40, 41, 43], [28, 33, 38, 43])
    frets = [f for _, f in pos]
    assert max(frets) - min(frets) <= 4
    assert notation.fingering([10], [28, 33, 38, 43]) == [None]  # poniżej gryfu


def test_tab_first_note_on_downbeat():
    g = make_grid(offset=0.43)
    q = rhythm.quantize([note(0.43, 0.6, 28), note(0.68, 0.8, 31)], g, "16")
    tab = notation.generate_tab(q, g, ["E", "A", "D", "G"], "16").splitlines()
    e_line = next(line for line in tab if line.startswith("E "))
    assert e_line.startswith("E |0-----3")  # „raz” i druga ósemka (kolumna 2 z 16)


def test_musicxml_measures_are_full_and_tied_across_barline():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.25, 28), note(1.5, 2.5, 33)], g, "16")  # druga przez kreskę
    root = ET.fromstring(notation.notes_to_musicxml(q, g).split("\n", 2)[2])
    measures = root.findall("./part/measure")
    for m in measures:
        assert sum(int(n.find("duration").text) for n in m.findall("note")) == 4 * notation.DIVISIONS
    ties = [t.get("type") for t in root.iter("tie")]
    assert ties.count("start") == ties.count("stop") >= 1


def test_midi_export_has_tempo_map():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.4, 28)], g, "16")
    assert notation.notes_to_midi_b64(q, g)


# ── tabulatura jako dane (renderer SVG) ──────────
def test_tab_data_eighths_and_rest_fill_the_bar():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(i * 0.25, i * 0.25 + 0.2, 28) for i in range(4)], g, "16")  # 4 ósemki E1
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    assert d["strings"] == ["G", "D", "A", "E"] and d["bars"] == 1
    assert [(n["pos"], n["kind"], n["string"], n["fret"]) for n in d["notes"]] == \
        [(i * 0.5, "eighth", 3, 0) for i in range(4)]  # struna E na dole, pusta
    assert [(r["pos"], r["kind"]) for r in d["rests"]] == [(2.0, "half")]


def test_tab_data_fingering_matches_ascii_and_values():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.75, 36), note(0.75, 1.0, 40)], g, "16")  # ćwierćnuta z kropką + ósemka
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    expected = notation.fingering([36, 40], notation.tuning_to_midi(["E", "A", "D", "G"]))
    assert [(n["string"], n["fret"]) for n in d["notes"]] == [(3 - s, f) for s, f in expected]
    assert (d["notes"][0]["kind"], d["notes"][0]["dots"]) == ("quarter", 1)
    assert d["notes"][1]["kind"] == "eighth"


def test_tab_data_three_four_and_empty_bar():
    g = make_grid(offset=0.0, bpb=3)
    q = rhythm.quantize([note(0.0, 0.4, 28), note(3.0, 3.4, 33)], g, "16")  # takty 1 i 3 (2 pusty)
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    assert d["beats_per_bar"] == 3 and d["bars"] == 3
    assert [n["bar"] for n in d["notes"]] == [0, 2]
    empty = [r for r in d["rests"] if r["bar"] == 1]
    assert [(r["pos"], r["kind"], r["dots"]) for r in empty] == [(0.0, "half", 1)]  # pełny takt 3/4


def test_tab_data_note_held_over_barline_is_not_a_rest():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(1.5, 2.5, 28)], g, "16")  # od 4. beatu taktu 1 przez 2 beaty
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    n = d["notes"][0]
    assert (n["bar"], n["pos"], n["kind"]) == (0, 3.0, "quarter")
    assert [(t["bar"], t["kind"]) for t in n["tail"]] == [(1, "quarter")]
    assert [(p["bar"], p["pos"], p["kind"]) for p in n["pieces"]] == [(0, 3.0, "quarter"), (1, 0.0, "quarter")]
    assert all(r["pos"] >= 1.0 for r in d["rests"] if r["bar"] == 1)  # bez pauzy pod łukiem


def test_tab_data_pieces_follow_beats():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.25, 1.0, 28), note(1.0, 1.75, 33)], g, "16")
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    synco, dotted = d["notes"]
    # ósemka na „i” + ćwierćnuta na beacie 2 zamiast ćwierćnuty z kropką przez beat
    assert [(p["pos"], p["kind"], p["dots"]) for p in synco["pieces"]] == [(0.5, "eighth", 0), (1.0, "quarter", 0)]
    # od beatu jedna wartość: ćwierćnuta z kropką bez łuku
    assert [(p["pos"], p["kind"], p["dots"]) for p in dotted["pieces"]] == [(2.0, "quarter", 1)]


def test_tab_data_has_times_for_the_player():
    g = make_grid(offset=0.43)
    q = rhythm.quantize([note(0.43, 0.6, 28), note(1.43, 1.9, 33), note(2.93, 3.2, 31)], g, "16")
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    assert len(d["beat_times"]) == d["bars"] * 4 + 1
    assert d["beat_times"][0] == pytest.approx(0.43, abs=1e-3)
    assert np.all(np.diff(d["beat_times"]) > 0)
    assert [n["pitch"] for n in d["notes"]] == [28, 33, 31]
    assert d["notes"][1]["start"] == pytest.approx(d["beat_times"][2], abs=1e-3)  # beat 3 taktu 1
    assert all(n["end"] > n["start"] for n in d["notes"])


def test_key_estimate_and_spelling():
    e_minor = [28, 30, 31, 33, 35, 36, 38, 40, 28, 31, 35, 28]  # E F# G A H C D E …
    notes = [{"pitch": p, "beats": 1.0} for p in e_minor]
    key = notation.estimate_key(notes)
    assert key["fifths"] == 1
    assert notation.spell(39, {"fifths": 1, "mode": "minor", "tonic": 4})[:2] == (1, 1)    # D# w e-moll
    assert notation.spell(34, {"fifths": -1, "mode": "major", "tonic": 5})[:2] == (6, -1)  # B w F-dur
    assert notation.spell(35, {"fifths": -1, "mode": "major", "tonic": 5})[:2] == (6, 0)   # H w F-dur
    assert notation.spell(37, {"fifths": -1, "mode": "minor", "tonic": 2})[:2] == (0, 1)   # C# w d-moll
    # E1 (pusta E) zapisuje się jako E2: pierwsza linia dodana pod pięciolinią
    assert notation.staff_step(28, {"fifths": 0, "mode": "major", "tonic": 0}) == (16, 0)


def test_staff_accidentals_last_until_barline():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.2, 30), note(0.5, 0.7, 30), note(1.0, 1.2, 29), note(2.0, 2.2, 30)], g, "16")
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")  # mniej niż 8 nut: bez znaków przy kluczu
    assert d["key"]["fifths"] == 0
    # F#, F# (krzyżyk obowiązuje), F (kasownik), F# w następnym takcie (znów krzyżyk)
    assert [n["staff"]["acc"] for n in d["notes"]] == [1, None, 0, 1]


def test_musicxml_is_written_for_bass_with_key():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.25, 28)], g, "16")
    root = ET.fromstring(notation.notes_to_musicxml(q, g).split("\n", 2)[2])
    assert root.find(".//transpose/octave-change").text == "-1"
    assert root.find(".//key/fifths").text == "0"
    pitch = root.find(".//note/pitch")
    assert (pitch.find("step").text, pitch.find("octave").text) == ("E", "2")  # brzmi E1
