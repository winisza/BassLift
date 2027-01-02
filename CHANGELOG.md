# Changelog

All notable changes to BassLift will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Ideas under consideration (no commitments):

- Web UI hosted version (no local backend needed)

## [0.6.1] - 2027-01-02

QoL update: the score follows the music, repeated bars can be written as repeats, songs can be renamed in place, and the song header is easier to read.

### Added

- **Repeats**: a switch in *Tuning and notation* writes repeated bars once, like printed music: repeat signs with `×2`, `×3`…, first and second endings, and multi-bar rests. Only bars with the same notes at the same places are folded (note lengths may differ). During playback the label counts the passes (`2/4`), and the cursor, loops and clicks work on the folded score. Off by default; exported files are not changed. `tab_data` has `repeats`
- **Song names can be changed at any time**: double-click the name, as in Finder, in the song header, in the library, before the transcription starts or while it runs. Enter or a click elsewhere saves, Esc cancels, F2 starts from the keyboard. The name is used for exported files and kept when the same recording is added again; the library still shows the original file name in the tooltip and finds songs by both. API: `POST /api/library/{id}/rename`, results have `title`

### Changed

- **Song header**: tempo, time signature and key stand out in one common style, note count and length stay quiet. A recording that is not at A=440 shows a small tuner scale with the offset in cents; the tooltip gives the pitch in Hz

### Fixed

- **The score follows playback**: it never scrolled by itself, because the position of the current line was read in a way that does not exist for SVG. Now the playing line moves to the top with the next lines below it. A loop or a repeat that fits on the screen stays still, and after you scroll by hand the score waits 4 seconds before following again
- `scripts/build_macos_app.sh` kept the old version number in the app when it updated an existing build

### Known limitations

- The tuner scale can be missing for a recording that is off by up to about a third of a semitone: the offset is shown only when correcting it makes the note detector surer of the pitches

## [0.6.0] - 2026-12-31

BassNet, a note detector made for this app: note F1 on full mixes 0.71 → 0.92, on a real electric bass 0.76 → 0.96, in less than half the time on a CPU. Steadier bar lines, triplets and sixteenths in one song, fingering that follows the hand, playing techniques in the tab, and an interface reorganised around the song.

### Added

- **BassNet**, a small network made for this app (2 M parameters, 4 MB, CPU), is the new default note detector. It gives pitch, note starts and playing technique in one pass and replaces CREPE plus onset detection. Note F1: full mixes 0.71 → 0.92 (BabySlakh), real electric bass 0.76 → 0.96 (IDMT), real jazz recordings 0.70 → 0.92 (FiloBass)
- **Playing techniques in the tab**: dead notes (`x`), hammer-ons and pull-offs (`h`, `p`), slides (`/`, `\`), natural harmonics; dead notes also in the notation and MusicXML (x notehead). `tab_data` notes have `mark`
- `train/`: everything needed to rebuild BassNet (physical string model, line generator, data preparation, training)
- Evaluation sets: FiloBass (13 real double-bass recordings by players not used in training) and single notes by technique (`eval/techniques.py`)

### Changed

- **Bar lines** come from one steady meter fitted to the whole song. Before, one beat missed by the tracker moved every later bar line
- **Rhythm grid *Auto*** picks 1/16, 1/8T or 1/16T for every beat instead of one grid per song; the result shows `1/16 + 1/8T` when both occur
- **Fingering** follows the hand position, so lines in the middle of the neck no longer jump to open strings: same string and fret as a human player in 86 % of notes (was 66 %)
- **BS-RoFormer is about twice as fast** and needs 1 GB less memory with the same quality: it computes only the stem that is needed, chunks overlap by 1 s instead of half, and CPUs with bf16 support use it. A whole extraction of one minute of music on 4 CPU cores takes 80 s instead of 208 s. The backing track is now exactly the mix minus the bass
- The recording's tuning is measured before note detection, so detuned recordings are no longer rounded to the wrong semitone. The correction is kept only when it makes the detector surer of the pitches, because evenly repeated identical notes (programmed bass) can look detuned
- **Interface reorganised around the song.** The sidebar is only the library and *New song*; choosing a file, progress and the result are separate screens in the main area, and starting a new song keeps the current result (*Back to the result*)
- Tuning, rhythm grid, note detection and pitch tracking moved to a *Tuning and notation* panel next to the score, with the tuning drawn as strings in tab order. The separation model is chosen only for a new file, where it has an effect
- One bottom bar: player plus a metronome menu, which also holds the click that follows the song
- *Save* lists every format (MIDI and isolated bass no longer have to be ticked before extraction) and copying the tab
- Song title with one line of details instead of a row of pills; warnings only when there is something to warn about
- Theme, language and library limit moved to the *…* menu; the server status shows only when the connection is lost
- Readable secondary text in both themes (at least 4.5:1), one spacing and type scale, line icons; the vocals mode uses the same player controls
- Phone and tablet: slide-in library, tuning panel over the lower part of the score, no page scrolling

### Fixed

- Opening a library song made with another separation model no longer claims that BS-RoFormer is unavailable
- The empty *Vocals + Instrumental* screen no longer promises a tab and MIDI
- Dropping a file while a job was running could enable the run button
- A failed job no longer takes away the previous result
- M4A and AAC files work again. With librosa 1.0 or newer, which new installations get, both separation models rejected them; the bundled ffmpeg now decodes them first
- An *h* or *p* over the first note of a line no longer covers the bar number

### Upgrading

- Songs already in the library keep their notes from CREPE. To get the better ones, open the song and set *Note detection* to BassNet; no new separation is needed

## [0.5.0] - 2026-12-25

Practice player with a backing track, loop and slow-down, standard notation in bass clef, tuning presets with 5-string support, and a song library that reopens songs instantly — in a desktop-style window with the tab drawn like a score.

### Added

- **Song library** in the sidebar: every extracted song is kept on disk (original, bass and backing as FLAC, analysis) under `~/Library/Application Support/BassLift/library`. Clicking a song reopens it in ~0.1 s, without separation or pitch tracking, with the settings last used for it (tuning, threshold, grid, engine). Uploading the same recording again (matched by SHA-256, any file name) is just as fast. Size limit 1–50 GB (default 3 GB) with least-recently-opened eviction; remove a song with ✕ (two clicks); search field from 7 songs up. API: `GET /api/library`, `POST /api/library/{id}/open`, `GET /api/library/{id}/original`, `DELETE /api/library/{id}`, `POST /api/library/limit` — answered only for this computer (other websites get HTTP 403), the rest of the API stays open
- **Tuning presets** in a drop-down: Standard, Drop D, ½ step down, whole step down, Drop C, low B (B E A D), tenor (A D G C), 5-string (B E A D G), 5-string high C; *Custom* lets you type each string (D, Eb, F#; H and es/is accepted). The choice is remembered; changing it re-computes the tab in a fraction of a second
- **5-string bass**: tab, ASCII tab and fingering for 5 strings (`tuning=B,E,A,D,G`)
- Notes that can't be played in the chosen tuning are kept (notation, player) and marked with a red `?` in the tab; the result bar counts them and suggests a tuning that fits, switching on click
- Tunings lowered as a whole are written like in published bass books: notation as in standard tuning / Drop D, a line above the score (e.g. *Tune down ½ step: E♭–A♭–D♭–G♭*), key shown as sounding key plus written key. `tab_data` has `tuning` (names, open strings, base, transpose), `concert_key`, `out_of_range` and per-note `out`
- **Practice mode** under the score: play the original, the backing track without bass, or the isolated bass; a cursor follows the music and the note being played lights up; click the score to jump there, drag across bars for an A–B loop (Shift+click extends it, double-click loops one bar); tempo 50–120% without changing pitch; optional synthesized playback of the transcription on top of the recording (to check it by ear) and a click on the detected beats. Space plays/pauses, ←/→ jump a bar, Esc clears the loop. Track, tempo, synth and click choices are remembered
- **Standard notation in bass clef**: switch between TAB, notation, and notation + TAB in one system. The key is estimated from the notes (Krumhansl–Kessler profiles) and shown as a key signature; notes are spelled in that key, accidentals last until the bar line, ledger lines, ties across bar lines and system breaks, beams, flags, dots, triplets and rests are drawn. Written an octave above sounding, as usual for bass. The view is remembered
- Backing track without bass is saved with every extraction (download from the *Save* menu); job results include `audio.bass` / `audio.backing` paths for the player and `tab_data` has `key`, per-note `pitch`, `start`/`end`, `staff`, `pieces`, `tail`, and `beat_times`
- Detected key shown next to BPM and meter
- `eval/diagnose.py`: assigns every missed or extra note to a cause and reports how much note F1 fixing it would give; `eval/evaluate.py` also measures the written rhythm (place in the bar, bar-line shift, note length) and supports IDMT-SMT-Bass-Single-Track, 17 lines played on a real bass

### Changed

- MusicXML: in tunings lowered as a whole, notes are written as in standard tuning with the matching `<transpose>` interval
- Tuning names shown as Eb, F# (were upper-cased, e.g. EB); an invalid tuning is rejected with HTTP 400 instead of silently becoming E
- MusicXML: key signature from the detected key, notes spelled in that key, written an octave up with an octave-transposition element (so notation programs show bass notation and play the right pitch)
- Download buttons grouped into one *Save* menu
- **Desktop-style window** instead of a scrolling page: toolbar, sidebar (file, settings as a form, run, progress), result area filling the window, metronome as a bottom bar; panels resize with the window, only the tab area scrolls; single-column fallback below 900 px (phone, tablet)
- **Tab drawn like in a score** (SVG): strings as a staff, fret numbers on the lines, TAB clef, time signature, bar numbers, rhythm below the staff (stems, beams, dots, triplets, rests); bars re-flow to the window width on resize. `/extract` and job results include `tab_data` (notes with bar, position, string, fret and note value, plus rests); the ASCII `tab` stays for copy/.txt
- Drop a file anywhere on the window; shortcuts ⌘O (choose file), ⌘↵ (run), ⌘+ / ⌘− / ⌘0 (zoom, remembered)
- BassLift.app window 1280×820 by default (minimum 960×620)

### Fixed

- Notes below the lowest string (e.g. D1 in standard tuning) disappeared from the tab, the notation and the player; they are now kept and marked
- Result pills (tuning, key, etc.) now follow a language switch
- Switching to *Vocals + Instrumental* and back no longer discards the bass transcription (and vice versa): each mode keeps its own result, player and re-transcription settings
- A note held across a bar line was drawn as a rest in the next bar; it is now a tied note
- BassLift.app could show the previous version's interface for hours after an update: WKWebView heuristically cached the page (no `Cache-Control`). The page is now served with `Cache-Control: no-cache` and the window loads it with a one-off query parameter

## [0.4.0] - 2026-09-24

Major update: native macOS app, one-click launcher, rebuilt transcription pipeline (beat tracking, onset-anchored notes, BS-RoFormer separation) with measured accuracy — note F1 on BabySlakh 0.41 → 0.71 — background jobs with real progress, and instant re-transcription.

### Added

- **BassLift.app for macOS** (Apple Silicon, macOS 14+): native window (pywebview/WKWebView) with the server in-process, built with Briefcase by `scripts/build_macos_app.sh` into an ad-hoc-signed app (~1.3 GB) and DMG (~350 MB). Wheels for source-only dependencies are built locally; bytecode is precompiled so the running app never writes into its bundle
- Native "Save as" and clipboard through a JS→Python bridge (WKWebView does not handle downloads); closing the window or Cmd+Q stops everything; fixed local port so settings persist across launches; logs in `~/Library/Logs/BassLift`
- Fonts bundled locally (OFL) instead of Google Fonts — UI looks the same offline
- `python -m basslift` runs the native window from source; `BASSLIFT_SMOKETEST=<report.json>` runs an end-to-end UI test inside the app
- True one-click start: `BassLift.command` (macOS/Linux) and `BassLift.bat` (Windows) run `run.py`, which on first launch creates `.venv` and installs `requirements.txt` (CUDA PyTorch on NVIDIA machines), reuses a running instance, falls back to a free port if 8000 is taken, and opens the browser once the server is actually up
- Auto-shutdown: the page sends heartbeats (`POST /api/heartbeat`, `POST /api/bye` on tab close); `run.py` stops the server when no BassLift tab is open and no job is running
- `run.py --no-browser`
- Beat and downbeat tracking with `beat_this` on the full mix: bar lines follow the song, tempo changes don't drift the grid, meter from downbeats (half-bar, half-time and shuffle-in-triplets corrections)
- Quantization to subdivisions of the detected beats; new default grid **Auto** (1/16, or 1/8T for clearly swung songs); `grid` field in the `/extract` response
- Onset-anchored note segmentation: repeated notes split at bass onsets, note starts pulled to the onset (pitch trackers react 50–140 ms late)
- Whole-recording tuning estimation (A≠440), shown in the UI when it is ≥ 10 cents; `tuning_cents` in the response
- Tab fingering optimised over the whole phrase (Viterbi) instead of note by note; tab wrapped into systems; correct octaves for drop D/C and B-E-A-D tunings
- MIDI tempo map (bar by bar) and time signature; MusicXML ties across bar lines, dotted and triplet values
- Fallback when Demucs "loses" the bass (bass < 15 % of mix energy): transcribe the low band of bass + other
- `basslift/` package (`separation`, `rhythm`, `transcribe`, `notation`); `server.py` is HTTP only
- Background jobs with real progress: `POST /api/jobs`, `GET /api/jobs/{id}` (stage + fraction from Demucs chunks and CREPE batches); the UI polls instead of waiting on one long request
- Re-transcription without re-separation: `POST /api/jobs/{id}/retranscribe`; in the UI, changing threshold, grid, tuning or exports updates the tab in < 1 s, switching the engine re-runs only the pitch tracker
- One heavy job at a time (queue) to keep RAM bounded; jobs and files expire 30 min after last use
- Warning pill when the bass-separation fallback was used
- **BS-RoFormer SW** as the default separation model (via `audio-separator`): note F1 on BabySlakh 0.59 → 0.71, no lost-bass songs; htdemucs stays as the fast option and as automatic fallback when `audio-separator` is unavailable. Model (~700 MB) downloaded once to `~/.cache/basslift/models`, with a "downloading" stage in the UI; progress reported per chunk
- Bundled ffmpeg (`imageio-ffmpeg`) put on `PATH` for the separator — no system install; m4a/aac input now works
- `eval/`: synthetic test-set generator and evaluator (mir_eval note F1, beat/downbeat F, meter, tempo) for the synthetic set and BabySlakh, with a baseline comparison mode; `tests/` unit tests

### Changed

- GUI served by the backend connects automatically — no "Check" click, backend URL field and setup instructions hidden
- `/extract` and `/separate` no longer block the event loop (health checks and heartbeats answer during separation)
- CREPE runs on Apple Silicon (MPS); `demucs>=4.1.0` (MPS by default, reads MP3 without ffmpeg)
- Python 3.10+ required; `server.py` dev entry point binds to 127.0.0.1 instead of 0.0.0.0
- CREPE is the default engine (note F1 0.59 vs 0.41 for the previous pipeline on BabySlakh)
- Demucs runs in-process via `demucs.api` with the model cached between requests (no subprocess, no model reload)
- Onset detection from log-RMS rise instead of spectral flux (catches repeated notes, ~5 ms instead of ~23 ms bias)
- New dependencies: `beat_this`, `audio-separator`, `onnxruntime`, `imageio-ffmpeg`, `audioread`
- Progress-bar stage weights depend on the separation model (BS-RoFormer ≈ half of the time, htdemucs ≈ 15 %)
- `/extract` and `/separate` are now blocking wrappers around the same jobs

### Fixed

- Demucs was launched as `python` from `PATH` instead of the app's own interpreter — failed whenever the app ran from a virtualenv that wasn't activated
- CREPE engine returned zero notes: `fmin=30 Hz` is below CREPE's lowest bin (~31.7 Hz), which made torchcrepe mask every bin (periodicity NaN)
- Transcription step label always said "librosa pyin", even with CREPE selected
- CREPE with `batch_size=2048` needed ~37 MB RAM per frame (~76 GB) and pushed macOS into heavy swap; now 32 (~1.6 GB peak for a full extraction), GPU cache freed after each stage, `BASSLIFT_DEVICE=cpu` override
- Repeated notes were merged into one long note after quantization (8 eighths on E → 1 note)
- Quantization grid was anchored at 0 s with a single BPM, so every note after a non-zero start or a slightly wrong tempo landed in the wrong place in the bar
- BPM was limited by librosa's tempo resolution (e.g. 117/123 instead of 120) and differed between engines

## [0.3.0] - 2026-05-25

Major update: neural transcription engine (CREPE) alongside librosa pyin, one-click launcher, light/dark theme switcher, expanded metronome (timbres + meter + multi-accents), and a UX pass on the settings panel.

### Added

**Transcription — CREPE engine**

- New neural pitch tracker as a selectable alternative to librosa pyin: `torchcrepe` `full` model on 16 kHz resampled bass audio
- Engine selector dropdown in section "02 — Settings" (librosa pyin / CREPE neural), persisted to `localStorage`
- Backend: `transcription_engine` form field on `POST /extract`; new `transcribe_bass_crepe()` function reuses every existing post-processing helper (`segment_notes`, `quantize_to_grid`, `merge_close_notes`, `filter_notes`, BPM / onset / time-sig detection) — only the f0 source changes
- Adaptive periodicity threshold (mapped from the existing 0–127 confidence slider), median/mean smoothing per torchcrepe recommendations, lighter octave-error correction (CREPE rarely octave-halves)
- GPU used automatically when CUDA is available
- Lazy import with a clear HTTP 500 message if `torchcrepe` is not installed — pyin keeps working
- ~150 MB CREPE model downloaded on first use
- New dependency: `torchcrepe>=0.0.23`

**One-click launcher**

- `run.py` — Python launcher that starts uvicorn on `127.0.0.1:8000` and opens the browser after the port binds
- `BassLift.bat` — Windows double-click launcher (`cd /d "%~dp0"` + `python run.py` + `pause` so errors are visible)
- FastAPI now serves the GUI directly: `GET /` returns `web_gui.html`, `logo/` mounted as static files — no more `file://` opens, no CORS friction
- Frontend auto-points `#backendUrl` at `window.location.origin` when loaded over http(s), so the same HTML works on any host/port

**Theme switcher (light theme)**

- New light theme: cream background (`#f5efe1`), navy accent (`#1a2a52`), navy primary buttons with cream text
- Dark/light toggle next to the language switcher in the header (`●` / `○`), persisted to `localStorage('basslift_theme')`
- `:root[data-theme="light"]` block overrides theme tokens; dark stays the default (no regression for existing users)
- 6 new CSS tokens introduced to absorb previously hardcoded colors: `--accent-soft`, `--accent-glow`, `--accent-glow-strong`, `--red-soft`, `--red-border`, `--btn-text-on-accent`

**Metronome — timbres, meter, accents**

- Three selectable timbres from a dropdown:
  - "Electronic" — existing 880→440 Hz sine sweep
  - "Classic mechanical" — band-pass-filtered noise burst (dry wood-tick)
  - "Subtle" — soft 600 Hz sine with 5 ms attack
- Time signature dropdown: 2/4, 3/4, 4/4, 5/4, 6/8, 7/8 (4/4 default)
- Multi-accent selector — one toggle button per beat in the bar; accent = same timbre an octave up, ~1.6× louder
- Stronger beat-indicator flash on accented beats (`.beat-accent` with wider glow)
- New i18n keys (PL + EN): `metro_timbre`, `metro_meter`, `metro_accents`, `timbre_beep` / `timbre_mechanical` / `timbre_soft`

**Settings panel — collapsible**

- Section "02 — Settings" is now wrapped in `.settings-collapse` with a clickable header (arrow `▼`/`▲`), mirroring the existing instructions pattern
- Collapsed by default; expansion state persisted to `localStorage('basslift_settings_open')`

### Changed

- `server.py`: `app` and `VERSION` bumped to 0.3.0
- `POST /extract` accepts `transcription_engine` ("pyin" | "crepe"); logs the engine label in step 2/3
- `requirements.txt`: added `torchcrepe>=0.0.23`
- `README.md`: "How it works" now documents both pitch engines and the CREPE model download
- All `<audio>` elements (`inputAudio`, `outputAudioBass`, `outputAudioTarget`, `outputAudioAccomp`) are tracked centrally for stop/exclusivity
- Hardcoded color literals (6 occurrences across upload area, status dot, Run button text, error box, beat indicator) replaced with CSS variables — no visual change for the dark theme

### Fixed

- **Audio kept playing after tab switch / new extraction** — players were hidden via class removal but the underlying `<audio>` was never paused. Introduced `stopAllAudio()` and called it from: Run button handler, `applyMode()` (tab switch), and `fileRemove` handler
- **Two players could play simultaneously** — added `play` listeners on every `<audio>` that pause all others on start, so a new player always stops the previous one

[Unreleased]: https://github.com/winisza/BassLift/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/winisza/BassLift/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/winisza/BassLift/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/winisza/BassLift/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/winisza/BassLift/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/winisza/BassLift/compare/v0.2.0...v0.3.0

## [0.2.0] - 2026-05-18

Major update: built-in audio players, metronome, transcription quality improvements, and MusicXML export.

### Added

**Audio Players**

- Built-in input audio player — appears after file upload, allows playback of the original track
- Three output audio players (Bass, Target, Accompaniment) — appear after extraction with playable separated stems
- Dark-theme styling with inverted color filter for native `<audio>` controls

**Metronome**

- Standalone "play along" metronome section, always visible (not gated behind extraction)
- BPM input field with 30–300 clamped range, defaults to 120
- Start/Stop toggle using Web Audio API oscillator (880→440 Hz sine wave, 60 ms decay)
- Visual beat indicator circle with accent glow flash on each beat
- Tap Tempo button — averages last 8 taps with 2-second auto-reset timeout
- Auto-fills BPM from extraction results when available
- Lookahead scheduler (Chris Wilson technique) for drift-free timing

**Transcription Quality — Pitch**

- Median filter on MIDI pitches — smooths 1–2 frame outliers using rolling median
- Octave error correction — detects and fixes ±12 semitone jumps in short runs
- Adaptive confidence threshold — per-frame threshold using rolling standard deviation of f0
- Post-quantization note merge — merges consecutive same-pitch notes separated by less than one grid duration

**Transcription Quality — Rhythm**

- Multi-method BPM detection — cross-validates `librosa.feature.tempo()` with multiple start hints against `librosa.beat.beat_track()`
- Onset-assisted note boundaries — forces note splits at percussive attacks using `librosa.onset.onset_detect`
- Time signature detection (3/4 vs 4/4) — compares downbeat strength ratios across beat groupings
- Onset-aware quantization — prefers onset times over raw pYIN times when within half a grid step

**MusicXML Export**

- One-click MusicXML export for MuseScore compatibility
- Full bass clef notation with correct pitches, tempo marking, and time signature
- Uses stdlib `xml.etree.ElementTree` — no new dependencies
- Greedy rest decomposition into valid notation durations (whole, half, quarter, eighth, 16th)
- Download button appears after extraction (PL: "Pobierz MusicXML" / EN: "Download MusicXML")

**i18n**

- New translation keys (PL + EN): metronome labels, audio player labels, MusicXML button, time signature meta pill

### Changed

- `transcribe_bass()` now returns `(notes, bpm, duration, time_sig)` (was 3 values)
- `segment_notes()` accepts optional `onset_times` for onset-assisted boundaries
- `quantize_to_grid()` accepts optional `onset_times` for onset-aware snapping
- `generate_tab()` accepts `time_sig`; bar duration and column count adapt to time signature; footer includes metrum
- `/extract` response now includes `time_sig` and `musicxml_b64` fields
- Time signature displayed as meta pill in extraction results UI
- Version bumped to 0.2.0

### Fixed

- TDZ crash in `applyLang()` — `typeof` check on `let`-declared variable threw during script init; replaced with DOM class-based check
- MusicXML button visibility — `mode-bass-only` class caused `applyMode()` to override initial hidden state; button visibility now managed solely by extraction logic

### Known limitations resolved

- ~~Time signature is not detected — output assumes 4/4~~ → auto-detected (3/4 or 4/4)
- ~~MusicXML export~~ → implemented with one-click download

## [0.1.0] - 2026-05-12

First public release. Local audio tool with two operating modes.

### Added

**Bass → Tablature mode**

- Bass line extraction using Demucs (`htdemucs`, `htdemucs_ft`, `mdx_extra`)
- Monophonic pitch detection via librosa `pyin` (probabilistic YIN)
- ASCII tablature generation for standard 4-string bass tuning (EADG)
- Custom tuning support (drop tunings, alternate tunings)
- Confidence threshold slider (0–127) to balance recall vs. precision
- Quantization grid options: 1/8, 1/8T, 1/16, 1/16T (eighths, sixteenths, triplets)
- MIDI export (`.mid`) using `midiutil`
- Isolated bass stem download (`.wav`)
- Frequency detection range: 30 Hz – 262 Hz (E1 – C4, covers up to 17th fret on G string)

**Vocals + Instrumental mode**

- Source separation for vocals, drums, bass, or other stems
- Both target stem and complement (e.g. instrumental) available as WAV
- Cached download endpoint with automatic 10-minute cleanup

**Frontend**

- Single-file HTML/CSS/JS interface, no build step required
- Polish and English translations with persistent language preference
- Mode switcher (Bass → Tab / Vocals + Instrumental)
- Obsidian/cobalt color scheme with muted copper accent
- Live progress indicator with per-step status
- Backend connection check with version display
- Boldonse logo and brand assets (PNG + SVG)

**Backend API**

- `GET /health` — version and status
- `POST /extract` — bass transcription pipeline
- `POST /separate` — generic stem separation
- `GET /download/{id}` — fetch cached stem file
- CORS enabled for local frontend usage

**Project**

- MIT license
- Documentation: README, GitHub setup guide
- `.gitignore` configured for macOS, Windows, Python, and project-specific artifacts
- GPU acceleration documentation (NVIDIA CUDA / Apple Silicon MPS)

### Known limitations

- Pitch detection is monophonic — chords on bass are not transcribed correctly
- Techniques (slap, hammer-on, pull-off, slide, ghost notes) are not detected
- BPM detection assumes steady tempo; free-time playing produces erratic results
- Time signature is not detected — output assumes 4/4
- First Demucs run downloads ~300 MB of model weights

[0.2.0]: https://github.com/winisza/BassLift/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/winisza/BassLift/releases/tag/v0.1.0
