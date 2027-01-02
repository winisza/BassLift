# BassLift

<p align="center">
  <img src="logo/basslift-logo-dark.png" alt="BassLift" width="500"/>
</p>

Local audio tool that does two things:

1. **Bass → Tablature** — extracts the bass line from a song, transcribes it to notes, and shows it as bass tab (4 or 5 strings) and/or standard notation in bass clef, with a practice player (backing track without bass, loop, slow-down). Optional MIDI, MusicXML, isolated bass and backing WAV.
2. **Vocals + Instrumental split** — separates a song into two stems (vocals/drums/bass/other + the rest) and lets you download both as WAV.
3. **Metronome** — built-in play-along metronome with tap tempo, auto-filled BPM from extraction.

Everything runs locally on your machine. No audio is ever uploaded to a third-party server.

On a Mac with Apple Silicon it runs as a native app (**BassLift.app**); on Windows and Linux in your browser via a one-click launcher — see [Quick start](#quick-start).

![BassLift in the dark theme: bass-clef notation with tab below it, two bars looped, the backing track without bass at 75% speed](docs/screenshot-notation.png)

*Notation and tab in one system: bars 8–9 are looped and the backing track plays without bass at 75% speed.*

![BassLift in the light theme: bass tab with repeat signs and a tuner scale in the song header, and the tuning and notation panel next to it](docs/screenshot-tab.png)

*Repeated bars written as repeats, with first and second endings; the red `2/2` counts the passes during playback. The header shows that this recording is 45 cents above A=440.*

The songs in the pictures come from [BabySlakh](https://zenodo.org/records/4603870), a part of Slakh2100 (CC BY 4.0), transcribed by BassLift without corrections.

> **Experimental** — this is a personal project in active development. Expect rough edges, breaking changes, and quirky behavior on edge cases. Feedback and issues welcome.
>
> **Best on modern GPU or Apple Silicon.** Demucs separation is the heaviest step — a 3-minute song takes ~5-30 seconds on an NVIDIA GPU (CUDA) or Apple Silicon (M1/M2/M3/M4 via MPS), versus 2-4 minutes on CPU. See [GPU acceleration](#gpu-acceleration-strongly-recommended) below.

![Status](https://img.shields.io/badge/status-experimental-orange)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## How it works

1. **Source separation:** BS-RoFormer SW (6 stems, via [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)) by default, or [Demucs](https://github.com/facebookresearch/demucs) `htdemucs` as the fast option. Models run inside the server process and stay loaded between songs. If separation "loses" the bass (Demucs put it into *other* on 3 of 19 test songs), BassLift transcribes the low band of bass + other instead.
2. **Beats, downbeats, meter:** [beat_this](https://github.com/CPJKU/beat_this) on the full mix, then a search for the best path with one steady meter through the whole song. A beat the tracker misses or adds therefore no longer shifts every bar line after it, and tempo changes don't drift the grid.
3. **Notes:** BassNet (`basslift/bassnet.py`), a small network (2 M parameters, 4 MB, runs on the CPU) trained for this app on physically modelled bass strings, sampled basses, [Slakh2100](https://zenodo.org/records/4599666) and real double-bass recordings ([FiloBass](https://zenodo.org/records/10069709)); see [train/](train/README.md). One pass gives pitch, note starts and playing technique. The tuning offset of the recording is measured and removed first. CREPE and `pyin` stay available as alternatives.
4. **Techniques:** dead notes (`x`), hammer-ons and pull-offs (`h`, `p`), slides (`/`, `\`) and natural harmonics (`‹12›`) are marked in the tab. Slap notes are transcribed, but thumb and pop are not labelled.
5. **Quantization:** to subdivisions of the *detected beats*, not a fixed 60/BPM grid from 0 s. The *Auto* grid picks 1/16, 1/8T or 1/16T for every beat, so triplets and shuffle can appear in one song with sixteenths.
6. **Tab:** string/fret chosen for the whole phrase at once by following the hand position on the neck, for 4- or 5-string tunings; drop tunings and B-E-A-D get correct octaves. Notes that can't be played in the chosen tuning stay in the notation and the player and are marked `?` in the tab. MIDI export carries a tempo map; MusicXML has ties across bar lines, dotted/triplet values, the estimated key and bass-clef octave transposition.
7. **Notation:** key estimated from a duration-weighted pitch-class histogram (Krumhansl–Kessler profiles); notes spelled in that key (sharps in sharp keys and for the minor leading tone, flats otherwise).

Code layout: `server.py` (HTTP), `basslift/` (`separation`, `rhythm`, `transcribe`, `notation`, `jobs`, `library`), `eval/` (accuracy measurement), `tests/`.

## Accuracy

Measured with `eval/evaluate.py` (mir_eval note F1: onset within ±50 ms and correct pitch, after snapping to the rhythm grid):

| Data | v0.3.0¹ | v0.5.0 (CREPE) | v0.6.0 (BassNet) |
|---|---|---|---|
| [BabySlakh](https://zenodo.org/records/4603870): 19 full mixes, 60 s each, **whole pipeline** | 0.41 | 0.71 | **0.92** |
| [IDMT-SMT-Bass-Single-Track](https://zenodo.org/records/7544099): 17 lines on a real electric bass | — | 0.76 | **0.96** |
| [FiloBass](https://zenodo.org/records/10069709): 13 real jazz recordings, double bass after separation, 60 s each | — | 0.70 | **0.92** |
| Synthetic set: 5 songs (offset start, 3/4, accelerando, detuned, funk 16ths), clean bass | 0.57 | 0.88 | **1.00** |
| BabySlakh with the clean bass stem (transcription alone) | — | 0.76 | **0.96** |
| Same string and fret as the human player (IDMT, correct notes given) | — | 66 % | **86 %** |
| Bar lines in the right place, 63 other Slakh songs² | — | 0.50 | **0.86** |

None of these recordings were used to train BassNet; the FiloBass test players do not occur in its training data either. Decoder settings were chosen on separate validation songs, but some rules (dead notes, choosing 1/16 or 1/8T, the player's timing offset) were designed after looking at errors in BabySlakh and IDMT, so those two numbers may be slightly optimistic. FiloBass was not used that way.

¹ v0.3.0 code (htdemucs) with the CREPE `fmin` fix applied — without it the CREPE engine returned no notes at all.
² F-measure of downbeats within ±70 ms; the songs were also used to tune the bar search. On the 19 BabySlakh excerpts it is 0.67 (was 0.63).

**Techniques on a real bass** (IDMT): 26 of 28 dead notes found, with 9 extra `x` on 920 notes. On isolated notes slides are recognised in about 9 of 10, and notes with vibrato or bends get the right pitch. Natural harmonics are the weak point: only about a quarter are labelled, and their pitch is often wrong.

**What still goes wrong:** two bass parts or chords at once (the tab has one voice), another low instrument that the separation leaves in the bass stem, bar lines after an inserted 2/4 bar or when the tracker takes beat 3 for beat 1, and tempo written at half or double value.

**Time and memory**, 60 s of a full mix on 4 CPU cores with bf16 support (no GPU):

| | v0.5.0 | v0.6.0 |
|---|---|---|
| Separation (BS-RoFormer SW) | 149 s | **78 s** |
| Note detection | 57 s | **0.7 s** |
| Whole extraction | 208 s | **80 s** |
| Peak memory | 3.0 GB | **1.95 GB** |

BS-RoFormer SW gives much better results than Demucs (with the old CREPE transcription on BabySlakh: htdemucs 0.59, htdemucs_ft 0.61, BS-RoFormer 0.71); htdemucs is faster.

To reproduce:

```bash
.venv/bin/pip install -r eval/requirements.txt
.venv/bin/python eval/make_synthetic.py
.venv/bin/python eval/evaluate.py --dataset synthetic
# download into eval/data/babyslakh_16k and eval/data/idmt_bass_single, then:
.venv/bin/python eval/evaluate.py --dataset babyslakh --dataset idmt
.venv/bin/python eval/diagnose.py --dataset babyslakh    # what causes the errors
.venv/bin/python eval/techniques.py                      # playing techniques, single notes
```

FiloBass and the technique set are prepared by the scripts in [train/](train/README.md).

Unit tests: `.venv/bin/python -m pytest tests`.

Set `BASSLIFT_DEVICE=cpu` to force CPU for separation and CREPE.

## Stack

- **Backend:** FastAPI + Uvicorn
- **Frontend:** single static HTML file (no build step)

## Requirements

- Python 3.10+
- ~4 GB RAM (CPU mode) or ~2 GB VRAM (GPU mode)
- ~800 MB disk for model weights, downloaded on first use: BS-RoFormer SW ~700 MB (in `~/.cache/basslift/models`), Demucs ~80 MB, beat_this. BassNet (4 MB) is included
- No system ffmpeg needed (a bundled binary from `imageio-ffmpeg` is used); m4a/aac input works
- A modern browser (Chrome, Firefox, Edge, Safari)

### GPU acceleration (strongly recommended)

Demucs is built on PyTorch and automatically uses your GPU if available. Without GPU acceleration, separating a 3-minute song takes 2–4 minutes on CPU; with GPU it takes 5–30 seconds.

**NVIDIA (CUDA)** — install PyTorch with CUDA support *before* installing the rest. Pick the right CUDA version for your driver at <https://pytorch.org/get-started/locally/>. Example for CUDA 12.1:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Then install the other dependencies:

```bash
pip install -r requirements.txt
```

Verify GPU is detected:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

**Apple Silicon (M1–M5)** — PyTorch's MPS (Metal Performance Shaders) backend is included by default, and both Demucs (4.1+) and CREPE use it automatically. Nothing to configure. Verify:

```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

**CPU only** — works everywhere, no extra setup. Just slower.

## Quick start

```bash
git clone https://github.com/winisza/BassLift.git
cd BassLift
```

### macOS (Apple Silicon) — BassLift.app, the default

A self-contained app with a native window: after building it you need no Python, Terminal or browser. macOS 14+.

```bash
scripts/build_macos_app.sh
```

About 2 minutes (Python 3.10+ is needed only for the build tools, ~2 GB disk in `build/`). Then open `dist/BassLift-0.6.1.dmg` (~350 MB) and drag **BassLift** into Applications. Launch it like any other app.

- Models are downloaded on first use (~900 MB) into the same caches the launcher uses (`~/.cache/…`), so both share them.
- Saving tab/MIDI/MusicXML/WAV opens a native "Save as" dialog; copy goes to the system clipboard.
- Logs: `~/Library/Logs/BassLift/basslift.log`.
- The app is signed ad hoc — fine on the Mac that built it. A copy moved to another Mac is blocked by Gatekeeper unless you right-click → Open (Developer ID signing and notarization are not set up).
- The native window also runs from source: `.venv/bin/python -m basslift`.
- Smoke test of a built app (runs an extraction through the UI, saves all exports, checks the clipboard):
  `open -W --env BASSLIFT_SMOKETEST=/tmp/report.json build/basslift/macos/app/BassLift.app`

### Windows, Linux, or without building — launcher in the browser

**Double-click the launcher**:

- **Windows:** `BassLift.bat`
- **macOS:** `BassLift.command` (if you downloaded a ZIP instead of cloning, right-click → Open the first time)
- **Linux / terminal:** `./BassLift.command` or `python run.py`

The launcher:

1. On first run creates a private `.venv` next to the app and installs everything from `requirements.txt` (a few minutes — PyTorch is big). On NVIDIA machines it installs the CUDA build of PyTorch automatically.
2. Starts the local server and opens BassLift in your browser.
3. Shuts itself down when you close the last BassLift tab (never while a job is still running).

Later starts take about a second. Useful flag: `python run.py --no-browser`. If you already manage your own environment with the dependencies installed, `run.py` uses it instead of creating `.venv`.

Development mode with auto-reload: `uvicorn server:app --reload --port 8000`.

## Modes

### Bass → Tablature

The window works like a desktop app: your library in a sidebar, the song filling the rest of the window, the player and metronome in one bar at the bottom — no page scrolling. Click *New song* or drop a file anywhere on the window, check the separation and tuning, and make the tab; the previous result stays one click away. The progress screen shows the real progress of separation and pitch tracking.

Double-click a song name to change it, as in Finder: in the song header, in the library, before the transcription or while it runs (Enter saves, Esc cancels, F2 from the keyboard). The header shows tempo, time signature and key; when the recording is clearly not at A=440, a small tuner scale shows how far off it is, so you can tune your bass to it.

The result can be shown as **TAB**, **notation** (5-line staff in bass clef, key signature from the detected key, written an octave above sounding as usual for bass) or **notation + TAB** in one system. It is drawn like in a score — stems, beams, rests, ties across bar lines — and re-flows to the width of the window. The *Save* menu has everything: copy the tab as text, .txt, MusicXML, MIDI, isolated bass and backing without bass (WAV).

The *Repeats* switch in *Tuning and notation* writes repeated bars once, as in printed music: repeat signs with `×2`, first and second endings, multi-bar rests. Bars are folded when their notes and note starts are the same; during playback the label shows the current pass (`2/4`). Exported files always contain every bar.

**Practice player** at the bottom:

- track: original, backing without bass (play along), or the isolated bass;
- a cursor follows the music and highlights the note being played, and the score scrolls with it (scroll by hand and it waits 4 seconds); click anywhere in the score to jump there;
- drag across bars to loop them (Shift+click extends the loop, double-click loops one bar, click outside or Esc to clear);
- tempo 50–120% without changing pitch;
- *Synth* plays the transcription on top of the recording, so wrong notes are easy to hear; *Click with the song* in the metronome menu adds a click on the detected beats.

Shortcuts: ⌘O choose a file, ⌘↵ run, ⌘+ / ⌘− / ⌘0 zoom (Ctrl instead of ⌘ on Windows/Linux); Space play/pause, ← / → previous / next bar, Esc clear loop.

Switching to *Vocals + Instrumental* and back keeps the result of each mode. In a narrow browser window (phone, tablet) the library slides in from a button in the toolbar and the tuning panel opens over the lower part of the score.

The *Tuning and notation* panel next to the score holds the settings of the open song: changing the tuning, grid or note detection re-computes the tab in well under a second (no new separation); switching the pitch tracking engine re-runs only that step.

**Library.** Every extracted song is kept in a library in the sidebar (name, length, BPM, key, tuning). Clicking a song reopens it in a fraction of a second — no separation, no pitch tracking — with the settings you last used for it (tuning, threshold, grid, engine). Uploading the same recording again, even under another name, is recognised by its SHA-256 and is just as fast. The library lives in `~/Library/Application Support/BassLift/library` (Windows: `%APPDATA%\BassLift\library`, Linux: `~/.local/share/basslift/library`; `BASSLIFT_LIBRARY_DIR` overrides). Each song stores the original file, the bass and the backing track as FLAC and the analysis — roughly 40–80 MB for a 4-minute song (less with an MP3 original). The size limit (1–50 GB, default 3 GB) is set in the *…* menu, next to theme and language; beyond it the least recently opened songs are removed. ✕ on a song (click twice) removes it.

**Tunings.** The tab follows the chosen tuning. If some notes are below the lowest string, they are marked with a red `?` and the song header suggests a tuning in which everything is playable (one click to switch). For tunings lowered as a whole (½ step, whole step, Drop C…), the notation follows published bass books: it is written as in standard tuning (or Drop D), so a note on the staff is the same place on the neck; a line above the score says e.g. *Tune down ½ step: E♭–A♭–D♭–G♭*, the song header shows the sounding key with the written key in brackets, and MusicXML carries the transposition so notation programs play the right pitch. Other tunings (Drop D, low B, 5-string) are written at sounding pitch.

Tunable parameters:

| Setting | Default | Notes |
|---|---|---|
| Separation model | BS-RoFormer SW | `htdemucs` is ~6× faster but less accurate (note F1 0.59 vs 0.71 on BabySlakh with CREPE); `htdemucs_ft` ~4× slower than htdemucs for +0.02 |
| Note detection | BassNet | CREPE and `pyin` are the previous engines: slower and less accurate, kept for comparison |
| Detection threshold | 40 (out of 127) | Lower = more notes, higher = only confident notes. 20–100 changes little; lower it when quiet notes are missing |
| Tuning | Standard (E A D G) | Presets: Drop D, ½ step down, whole step down, Drop C, low B (B E A D), tenor (A D G C), 5-string (B E A D G), 5-string high C (E A D G C); or type your own notes per string (D, Eb, F#; H and Polish es/is accepted). Remembered |
| Quantization | Auto | 1/16, 1/8T or 1/16T chosen for every beat; also manual 1/8, 1/8T, 1/16, 1/16T |

### Vocals + Instrumental split

Choose a song and what to extract (vocals, drums, bass, or other). You get two tracks to play and save as WAV. They are not kept in the library.

### Metronome

Play-along metronome in the bottom bar (always one click away) with a BPM input (30–300) and tap tempo. After extraction, the detected BPM auto-fills the metronome. Audio click with visual beat indicator flash.

## API endpoints

If you want to integrate the backend into your own tool:

```
POST /api/jobs                        → start a job (multipart: file, kind=extract|separate, settings) → {job_id}
GET  /api/jobs/{job_id}               → {state: queued|running|done|error, stage, progress 0..1, result}
POST /api/jobs/{job_id}/retranscribe  → new job with other settings (threshold, grid, tuning, engine,
                                        exports) — reuses separation and analysis, no Demucs re-run
GET  /api/library                     → {entries: [{id, name, opened, size, settings, summary}], used, limit} (bytes)
POST /api/library/{id}/open           → job from the library (same settings form as retranscribe) → {job_id}
POST /api/library/{id}/rename         → change the song name (form: title); the file name stays
GET  /api/library/{id}/original       → the original recording (player)
DELETE /api/library/{id}              → remove a song from the library
POST /api/library/limit               → set the size limit (form: limit_gb)
POST /extract                         → same as an extract job, answered when finished (blocking)
POST /separate                        → same as a separate job, answered when finished (blocking)
GET  /download/{file_id}              → fetch a cached stem WAV
GET  /bass/{file_id}                  → fetch isolated bass stem
GET  /health                          → version info
```

Jobs and their files are kept for 30 minutes after last use; separation and analysis of extract jobs also go to the library, so the same recording is never separated twice. One heavy job runs at a time (others wait as `queued`), which keeps memory use bounded. See `server.py` and `basslift/jobs.py` for parameters.

Any web page may call the API (CORS is open), except `/api/library*`: it holds your songs, so it answers only pages served from this computer and programs without a browser.

## Limitations

- Pitch detection is monophonic — chords on the bass won't be transcribed correctly.
- Slap thumb and pop are transcribed as notes but not labelled. Hammer-ons are marked only when the detector is sure, so some are missing.
- The meter comes from detected downbeats (x/4). 6/8 and 12/8 feels are written as 4/4 with triplets; 3/4, 4/4, 5/4 and 7/4 are recognised, one meter per song.
- Free-time playing (no steady pulse) will produce odd bar lines.
- With htdemucs, some mixes get the bass assigned to other instruments; BassLift then falls back to the low band, which is less accurate. BS-RoFormer (default) did not show this on the test set.
- The CREPE engine starts at C1 (32.7 Hz) and can't hear the open low B; BassNet reaches B0.
- The key is an estimate from the bass line alone; modal or chromatic lines can get a neighbouring key signature (the notes themselves are still right).

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

- [Demucs](https://github.com/facebookresearch/demucs) by Meta AI Research
- [librosa](https://librosa.org/) for audio analysis
- [FastAPI](https://fastapi.tiangolo.com/) for the backend
