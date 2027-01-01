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
    ("ADGC", [33, 38, 43, 48]),       # tenorowy
    ("BEADG", [23, 28, 33, 38, 43]),  # 5 strun
    ("EADGC", [28, 33, 38, 43, 48]),  # 5 strun, wysokie C
])
def test_tuning_octaves(names, expected):
    assert notation.tuning_to_midi(list(names)) == expected


def test_tuning_note_names():
    assert notation.tuning_to_midi(["Eb", "Ab", "Db", "Gb"]) == [27, 32, 37, 42]
    assert [notation.note_display(n) for n in ["eb", "E♭", "fis", "Es", "H", "c#", "F♯"]] == \
        ["Eb", "Eb", "F#", "Eb", "B", "C#", "F#"]
    assert notation.parse_note("X") is None and notation.parse_note("Ebb") is None


@pytest.mark.parametrize("names,base,transpose", [
    ("E A D G", "standard", 0),
    ("D A D G", "drop_d", 0),
    ("Eb Ab Db Gb", "standard", 1),
    ("D G C F", "standard", 2),
    ("C G C F", "drop_d", 2),          # Drop C = Drop D o cały ton niżej
    ("B E A D", None, 0),              # niskie B: nie „E o 2½ tonu niżej”
    ("A D G C", None, 0),
    ("B E A D G", "standard5", 0),
    ("Bb Eb Ab Db Gb", "standard5", 1),
])
def test_tuning_info_detects_tune_down(names, base, transpose):
    info = notation.tuning_info(names.split())
    assert (info["base"], info["transpose"]) == (base, transpose)
    assert info["names"] == names.split()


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


def test_tab_data_five_strings_and_notes_outside_the_tuning():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.2, 24), note(0.5, 0.7, 26), note(1.0, 1.2, 44)], g, "16")  # C1 D1 G#2
    d = notation.tab_data(q, g, ["E", "A", "D", "G"], "16")
    # w standardzie C1 i D1 nie da się zagrać: zostają (nuty, odtwarzacz), w TAB bez progu na strunie E
    assert [(n["string"], n["fret"], n["out"]) for n in d["notes"]] == [(3, None, "low"), (3, None, "low"), (0, 1, None)]
    assert d["out_of_range"] == 2 and all("staff" in n for n in d["notes"])
    d5 = notation.tab_data(q, g, ["B", "E", "A", "D", "G"], "16")
    assert d5["strings"] == ["G", "D", "A", "E", "B"] and d5["out_of_range"] == 0
    assert [(n["string"], n["fret"]) for n in d5["notes"]][:2] == [(4, 1), (4, 3)]
    tab = notation.generate_tab(q, g, ["B", "E", "A", "D", "G"], "16").splitlines()
    assert [line[:2] for line in tab[1:6]] == ["G ", "D ", "A ", "E ", "B "]
    tab4 = notation.generate_tab(q, g, ["E", "A", "D", "G"], "16")
    assert "E |?" in tab4 and "Poza zakresem stroju (?): 2" in tab4


def test_tune_down_is_written_like_standard():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([note(0.0, 0.2, 27), note(0.5, 0.7, 32)], g, "16")  # Eb1, Ab1 — puste struny
    d = notation.tab_data(q, g, ["Eb", "Ab", "Db", "Gb"], "16")
    std = notation.tab_data(rhythm.quantize([note(0.0, 0.2, 28), note(0.5, 0.7, 33)], g, "16"),
                            g, ["E", "A", "D", "G"], "16")
    # te same progi i ta sama pozycja na pięciolinii co E1, A1 w stroju standardowym
    assert [(n["fret"], n["staff"]) for n in d["notes"]] == [(n["fret"], n["staff"]) for n in std["notes"]]
    assert [n["pitch"] for n in d["notes"]] == [27, 32]  # odtwarzacz gra to, co brzmi
    assert d["tuning"]["transpose"] == 1
    root = ET.fromstring(notation.notes_to_musicxml(q, g, 1).split("\n", 2)[2])
    assert root.find(".//transpose/chromatic").text == "-1"
    pitch = root.find(".//note/pitch")
    assert (pitch.find("step").text, pitch.find("alter"), pitch.find("octave").text) == ("E", None, "2")


def test_concert_key_follows_the_recording():
    g = make_grid(offset=0.0, n=80)
    eb_minor = [27, 29, 30, 32, 34, 35, 37, 39, 27, 30, 34, 27]  # es-moll brzmiąco
    q = rhythm.quantize([note(i * 0.5, i * 0.5 + 0.4, p) for i, p in enumerate(eb_minor)], g, "16")
    d = notation.tab_data(q, g, ["Eb", "Ab", "Db", "Gb"], "16")
    assert (d["key"]["fifths"], d["key"]["mode"]) == (1, "minor")             # zapis: e-moll
    assert (d["concert_key"]["tonic"], d["concert_key"]["mode"]) == (3, "minor")  # brzmi: es/dis-moll


# ── ciągłe metrum, podziały i palcowanie ─────────
def beat_activations(beats, downbeats, total, miss=()):
    act = {k: np.full(int(total * rhythm.BEAT_FPS), -8.0, np.float32) for k in ("beat", "down")}
    for i, t in enumerate(beats):
        if i not in miss:
            act["beat"][int(round(t * rhythm.BEAT_FPS))] = 4.0
    for t in downbeats:
        act["down"][int(round(t * rhythm.BEAT_FPS))] = 2.0
    return act


def test_missed_beats_do_not_shift_later_bars():
    beats = 0.5 + 0.5 * np.arange(64)
    act = beat_activations(beats, beats[::4], 34.0, miss={13, 14, 30})  # sieć nie zauważyła 3 uderzeń
    found, down = rhythm.beats_from_activations(act)
    g = rhythm.build_grid(found, down, 34.0)
    assert g.beats_per_bar == 4
    assert np.allclose(np.mod(g.to_beats(beats[::4]) + 0.1, 4), 0.1, atol=0.08)


@pytest.mark.parametrize("bpb", [3, 4, 5, 7])
def test_meter_from_activations(bpb):
    beats = 0.3 + 0.45 * np.arange(70)
    found, down = rhythm.beats_from_activations(beat_activations(beats, beats[::bpb], 32.0))
    assert rhythm.build_grid(found, down, 32.0).beats_per_bar == bpb


def test_silence_gives_default_grid():
    quiet = np.full(2000, -9.0, np.float32)
    assert rhythm.build_grid(*rhythm.beats_from_activations({"beat": quiet, "down": quiet}), 40.0).bpm == 120.0


def test_auto_grid_mixes_sixteenths_and_triplets():
    g = make_grid(offset=0.0)
    starts = [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2 + 1 / 3, 2 + 2 / 3, 3, 3 + 1 / 3, 3 + 2 / 3, 4]
    q = rhythm.quantize([note(b * 0.5 + 0.004, b * 0.5 + 0.1, 28) for b in starts], g, "auto")
    assert [n["beat"] for n in q] == pytest.approx(starts, abs=1e-5)
    tab = notation.generate_tab(q, g, list("EADG"), "mixed")
    rows = [r for r in tab.splitlines() if r[:1] in "EADG" and "|" in r]
    assert len({len(r) for r in rows}) == 1  # struny równej długości mimo różnych podziałów


def test_fingering_stays_in_position_instead_of_open_strings():
    # C-dur w pozycji 3.–5. progu: D i G gra się na 5. progu, nie na pustych strunach
    assert notation.fingering([36, 38, 40, 41, 43, 45, 47, 48], [28, 33, 38, 43])[1] == (1, 5)
    # riff wokół pustej struny E zostaje na niej
    assert notation.fingering([28, 28, 31, 28, 30, 28], [28, 33, 38, 43])[0] == (0, 0)


def test_techniques_in_tab():
    g = make_grid(offset=0.0)
    line = [(0, 31, "normal"), (.5, 33, "legato"), (1, 36, "slide"), (1.5, 36, "dead"), (2, 57, "harmonic")]
    q = rhythm.quantize([{**note(b * .5, b * .5 + .2, p), "tech": k} for b, p, k in line], g, "16")
    d = notation.tab_data(q, g, list("EADG"), "16")["notes"]
    assert [n["mark"] for n in d] == ["", "h", "/", "x", "*"]
    assert d[0]["string"] == d[1]["string"]                      # hammer-on na tej samej strunie
    assert (d[4]["string"], d[4]["fret"]) in {(1, 7), (2, 5), (1, 19)}   # flażolet: próg węzła
    assert "<notehead>x</notehead>" in notation.notes_to_musicxml(q, g)


def test_unplayable_hammer_on_is_an_ordinary_note():
    g = make_grid(offset=0.0)
    q = rhythm.quantize([{**note(0, .24, 35), "tech": "normal"}, {**note(.25, .5, 40), "tech": "legato"}], g, "16")
    first, second = notation.tab_data(q, g, list("EADG"), "16")["notes"]
    assert second["mark"] == "" and (second["string"], second["fret"]) == (1, 2)   # struna D, a nie 7. próg A


def test_bassnet_decoder_repeats_and_dead_notes():
    from basslift import bassnet as bn
    n = 200
    pitch = np.full((n, bn.N_PITCH + 1), -9.0, np.float32)
    pitch[:, -1] = 0.0
    pitch[20:120, -1], pitch[20:120, 28 - bn.PITCH_LO] = -9.0, 0.0
    onset, tech = np.full(n, 0.01, np.float32), np.zeros((n, 7), np.float32)
    tech[:, 0] = 1.0
    onset[[20, 70, 150]] = 0.95
    tech[149:152] = np.eye(7)[bn.DEAD]
    notes = bn.decode({"pitch": pitch, "onset": onset, "tech": tech})
    assert [(round(x["start"], 1), x["pitch"], x["tech"]) for x in notes] == \
        [(0.2, 28, 0), (0.7, 28, 0), (1.5, 28, bn.DEAD)]


def test_bassnet_hears_a_synthetic_bass_line():
    sr, line = 16000, [(0.3, 28), (0.8, 33), (1.3, 33), (1.8, 40)]
    y = np.random.default_rng(0).normal(0, 1e-4, 3 * sr)
    for start, p in line:
        t = np.arange(int(0.45 * sr)) / sr
        f = 440 * 2 ** ((p - 69) / 12)
        y[int(start * sr):][:len(t)] += 0.3 * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 8)) * np.exp(-3 * t) \
            * np.clip((0.45 - t) / 0.03, 0, 1)   # palec tłumi strunę, zamiast ucinać dźwięk z trzaskiem
    grid = make_grid(offset=0.3)
    result = tr.finish(tr.analyze(y.astype(np.float32), sr, grid=grid))
    assert [n["pitch"] for n in result.raw_notes] == [p for _, p in line]
    assert all(abs(n["start"] - s) < 0.03 for n, (s, _) in zip(result.raw_notes, line))


@pytest.mark.parametrize("cents, ioi, random_phase", [(0, 0.125, False), (-40, 0.25, True)])
def test_retuning_only_when_the_recording_is_really_detuned(cents, ioi, random_phase):
    """Identyczne nuty co 125 ms (sekwencer) dają prążki widma co 8 Hz: pomiar stroju pokazuje −44 centy,
    choć nagranie stroi. Prawdziwe odstrojenie nadal ma być poprawione."""
    sr, line, rng = 16000, [28, 28, 33, 33, 38, 38, 33, 28] * 5, np.random.default_rng(0)
    y = np.zeros(int((len(line) * ioi + 1) * sr))
    t = np.arange(int(0.88 * ioi * sr)) / sr
    for k, p in enumerate(line):
        f, phase = 440 * 2 ** ((p - 69 + cents / 100) / 12), rng.uniform(0, 2 * np.pi) * random_phase
        y[int((0.25 + k * ioi) * sr):][:len(t)] += 0.27 * np.exp(-6 * t) * sum(
            a * np.sin(h * (2 * np.pi * f * t + phase)) for h, a in enumerate((1, .7, .5, .35, .25, .15), 1))
    assert abs(tr.recording_tuning(y.astype(np.float32))) >= tr.MIN_RETUNE
    done = []
    pred = tr.predict_bassnet(y.astype(np.float32), sr, progress=done.append)
    assert abs(100 * pred["tuning"] - cents) < 5 and (pred["rate"] == 1.0) == (cents == 0)
    assert done == sorted(done) and done[-1] == 1.0
    notes = tr.notes_bassnet(pred, 0.5, np.arange(len(y) // 160) * 0.01, np.ones(len(y) // 160))
    assert [n["pitch"] for n in notes].count(28) == line.count(28) and abs(len(notes) - len(line)) <= 1


def repeats_of(pattern):
    """Takty jako litery; kropka = pusty takt."""
    return notation.find_repeats([() if c == "." else ((0, c),) for c in pattern])


@pytest.mark.parametrize("pattern, expected", [
    ("ABCD", []),
    ("AABC", []),                                                    # znak za jeden takt niczego nie skraca
    ("XABABABY", [{"bar": 1, "len": 2, "times": 3, "ending": 0}]),
    ("AAAA", [{"bar": 0, "len": 1, "times": 4, "ending": 0}]),       # a nie dwa takty dwa razy
    ("ABCDABCE", [{"bar": 0, "len": 4, "times": 2, "ending": 1}]),
    ("ABCDABCDABCE", [{"bar": 0, "len": 4, "times": 3, "ending": 1}]),
    ("ABCDEABCFG", [{"bar": 0, "len": 5, "times": 2, "ending": 2}]),
    ("A....B", [{"bar": 1, "rest": 4}]),
    ("", []),
])
def test_repeats(pattern, expected):
    assert repeats_of(pattern) == expected


def test_repeats_never_hide_a_different_bar():
    """Rozwinięcie repetycji musi odtworzyć utwór takt po takcie."""
    rng = np.random.default_rng(3)
    for _ in range(60):
        riffs = ["".join(rng.choice(list("ABC."), rng.integers(1, 5))) for _ in range(3)]
        song = "".join(riffs[k] * r for k, r in zip(rng.integers(0, 3, 9), rng.integers(1, 5, 9)))
        played, i = "", 0
        for r in repeats_of(song) + [{"bar": len(song)}]:
            played += song[i:r["bar"]]
            if "rest" in r:
                played += "." * r["rest"]
            elif "len" in r:
                block, last = song[r["bar"]:r["bar"] + r["len"]], r["bar"] + r["len"] * r["times"]
                played += block * (r["times"] - 1) + block[:r["len"] - r["ending"]] + song[last - r["ending"]:last]
            i = len(played)
        assert played == song


def test_repeats_in_tab_data_ignore_note_length():
    g = make_grid(offset=0.0)
    riff = [(0, 28), (1, 31), (2.5, 33)]
    line = [note((8 * k + b) * .5 / 2, (8 * k + b) * .5 / 2 + .1 + .1 * (k % 2), p) for k in range(4) for b, p in
            [(2 * x, p) for x, p in riff]]
    d = notation.tab_data(rhythm.quantize(line, g, "16"), g, list("EADG"), "16")
    assert d["repeats"] == [{"bar": 0, "len": 1, "times": 4, "ending": 0}] and len(d["notes"]) == 12
