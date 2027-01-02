"""Zadania w tle bez modeli: separacja i analiza podstawione, liczymy wywołania."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from basslift import jobs, library, rhythm, separation, transcribe as tr  # noqa: E402
from basslift.library import Library  # noqa: E402
from test_pipeline import make_grid, pitch_track  # noqa: E402

SR = 22050


@pytest.fixture
def fake_models(monkeypatch):
    calls = {"separate": 0, "analyze": []}

    def separate(path, model="htdemucs", progress=None, target=None):
        calls["separate"] += 1
        if Path(path).suffix == ".m4a":
            raise OSError("cannot decode")
        for f in (0.5, 1.0):
            progress and progress(f)
        n = SR * 3
        t = np.arange(n) / SR
        bass = np.stack([0.5 * np.sin(2 * np.pi * 41.2 * t)] * 2).astype(np.float32)
        quiet = np.zeros_like(bass)
        return SR, {"bass": bass, "drums": quiet, "other": quiet, "vocals": quiet}

    def analyze(bass, sr, mix=None, engine="crepe", slider=40, grid=None, track=None, on_stage=None, pred=None):
        calls["analyze"].append({"engine": engine, "grid_reused": grid is not None})
        report = on_stage or (lambda *a: None)
        if grid is None:
            report("beats", 0.0)
            grid = make_grid(offset=0.0)
        for f in (0.0, 0.5, 1.0):
            report("pitch", f)
        track = pitch_track([(0.0, 0.4, 28), (0.5, 0.9, 31), (1.0, 1.4, 33)])
        track.engine = engine
        rms_t = np.arange(0, 3, 0.0116)
        return tr.Analysis(grid, track, np.array([0.0, 0.5, 1.0]), np.ones(3), rms_t,
                           np.ones_like(rms_t), 3.0)

    monkeypatch.setattr(separation, "separate", separate)
    monkeypatch.setattr(tr, "analyze", analyze)
    return calls


def params(**kw):
    return {**jobs.extract_params("htdemucs", 40, "E,A,D,G", "yes", "yes", "auto", "crepe"), **kw}


def upload(tmp_path, name="song.wav"):
    f = tmp_path / name
    f.write_bytes(b"x")
    return f


def test_extract_reports_progress_and_caches_analysis(tmp_path, fake_models):
    store = jobs.JobStore(tmp_path)
    seen = []
    orig = jobs.JobStore._reporter

    def spy(job, stages):
        report = orig(job, stages)
        return lambda stage, frac: (report(stage, frac), seen.append(job.progress))
    store._reporter = spy

    job = store.submit("extract", upload(tmp_path), params(), wait=True)
    assert job.state == "done", job.error
    assert job.progress == 1.0 and seen == sorted(seen)            # postęp tylko rośnie
    assert job.result["note_count"] == 3 and job.result["midi_b64"]
    assert (tmp_path / f"{job.result['bass_download_id']}.wav").exists()
    assert "crepe" in job.session.analyses


def test_retranscribe_same_engine_skips_separation_and_analysis(tmp_path, fake_models):
    store = jobs.JobStore(tmp_path)
    first = store.submit("extract", upload(tmp_path), params(), wait=True)
    again = store.retranscribe(first, params(slider=120, quantize="8"), wait=True)
    assert again.state == "done", again.error
    assert fake_models["separate"] == 1 and len(fake_models["analyze"]) == 1
    assert again.result["grid"] == "1/8" and again.result["job_id"] != first.id


def test_retranscribe_other_engine_reuses_beats(tmp_path, fake_models):
    store = jobs.JobStore(tmp_path)
    first = store.submit("extract", upload(tmp_path), params(), wait=True)
    other = store.retranscribe(first, params(engine="pyin"), wait=True)
    assert other.state == "done", other.error
    assert fake_models["separate"] == 1
    assert fake_models["analyze"][-1] == {"engine": "pyin", "grid_reused": True}


def test_separation_error_is_reported(tmp_path, fake_models):
    store = jobs.JobStore(tmp_path)
    job = store.submit("extract", upload(tmp_path, "song.m4a"), params(), wait=True)
    assert job.state == "error" and "cannot decode" in job.error


def test_m4a_is_decoded_for_both_models_and_leaves_no_files(tmp_path, monkeypatch):
    """librosa od 1.0 i demucs nie czytają m4a — przed separacją dekoduje je dołączony ffmpeg."""
    import subprocess
    import imageio_ffmpeg
    import soundfile as sf
    wav, m4a, seen = tmp_path / "a.wav", tmp_path / "ż a.m4a", []
    sf.write(wav, 0.3 * np.sin(2 * np.pi * 110 * np.arange(SR) / SR), SR)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(wav), str(m4a)], check=True)

    def model(path, *_):
        y, sr = sf.read(str(path))
        seen.append((Path(path), len(y) / sr, float(np.sqrt(np.mean(y ** 2)))))
        return sr, {"bass": np.stack([y, y]), "rest": np.stack([y, y])}

    monkeypatch.setattr(separation, "effective_model", lambda m: m)
    monkeypatch.setattr(separation, "_separate_roformer", model)
    monkeypatch.setattr(separation, "_separate_demucs", model)
    for name in ("bs_roformer_sw", "htdemucs"):
        separation.separate(m4a, name, target="bass")
        separation.separate(wav, name, target="bass")
    decoded, direct = seen[0::2], seen[1::2]
    assert all(p.suffix == ".wav" and p != wav and not p.exists() for p, _, _ in decoded)
    assert all(p == wav for p, _, _ in direct)
    assert all(abs(sec - 1) < 0.1 and abs(rms - 0.212) < 0.02 for _, sec, rms in decoded)

    broken = upload(tmp_path, "broken.m4a")
    with pytest.raises(RuntimeError, match="nie rozpoznano"):
        separation.separate(broken, "htdemucs")


def test_old_jobs_are_evicted_with_their_files(tmp_path, fake_models, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 2)
    store = jobs.JobStore(tmp_path)
    first = store.submit("separate", upload(tmp_path), params(stem="vocals"), wait=True)
    assert first.state == "done", first.error
    for _ in range(2):
        store.submit("separate", upload(tmp_path), params(stem="vocals"), wait=True)
    assert store.get(first.id) is None and not first.session.workdir.exists()


def test_workdir_stays_in_use_while_a_retranscription_lives(tmp_path, fake_models, monkeypatch):
    store = jobs.JobStore(tmp_path)
    first = store.submit("extract", upload(tmp_path), params(), wait=True)
    child = store.retranscribe(first, params(slider=90), wait=True)
    with store._lock:
        del store._jobs[first.id]            # rodzic wygasł, dziecko wciąż żyje
    assert store.in_use(first.session.workdir.name)
    assert store.get(child.id).session.workdir == first.session.workdir


def test_index_is_not_cached_by_the_webview():
    from fastapi.testclient import TestClient
    import server
    r = TestClient(server.app).get("/")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"


def test_extract_saves_backing_track_for_the_player(tmp_path, fake_models):
    store = jobs.JobStore(tmp_path)
    job = store.submit("extract", upload(tmp_path), params(export_bass=False), wait=True)
    assert job.state == "done", job.error
    audio = job.result["audio"]
    assert audio == {"bass": f"/bass/{job.id}_bass", "backing": f"/bass/{job.id}_backing"}
    assert (tmp_path / f"{job.id}_backing.wav").exists()
    again = store.retranscribe(job, params(slider=90), wait=True)
    assert again.result["audio"] == audio  # ta sama ścieżka — odtwarzanie się nie przerywa


def test_bad_tuning_is_rejected_with_400():
    from fastapi.testclient import TestClient
    import server
    r = TestClient(server.app).post("/api/jobs", files={"file": ("a.wav", b"RIFF")},
                                    data={"tuning": "E,A,X,G"})
    assert r.status_code == 400 and "strój" in r.json()["detail"]
    from basslift import jobs
    assert jobs.parse_tuning("eb, ab, db, gb") == ["Eb", "Ab", "Db", "Gb"]
    assert jobs.parse_tuning("B,E,A,D,G") == ["B", "E", "A", "D", "G"]


# ── biblioteka utworów ──────────────────────────
def lib_store(tmp_path):
    return jobs.JobStore(tmp_path / "cache", library=Library(tmp_path / "lib"))


def upload_named(tmp_path, name, data=b"song-bytes"):
    f = tmp_path / name
    f.write_bytes(data)
    return f


def test_same_file_again_skips_separation_and_analysis(tmp_path, fake_models):
    store = lib_store(tmp_path)
    first = store.submit("extract", upload_named(tmp_path, "a.wav"), params(name="Song.wav"), wait=True)
    assert first.state == "done", first.error
    lib_id = first.result["library_id"]
    assert lib_id and first.result["audio"]["mix"] == f"/api/library/{lib_id}/original"
    # to samo nagranie pod inną nazwą (np. po restarcie): bez separacji i bez analizy
    again = store.submit("extract", upload_named(tmp_path, "b.wav"), params(name="Copy.wav"), wait=True)
    assert again.state == "done", again.error
    assert fake_models["separate"] == 1 and len(fake_models["analyze"]) == 1
    assert again.result["library_id"] == lib_id
    assert again.result["tab"] == first.result["tab"]
    assert (tmp_path / "cache" / f"{again.result['audio']['backing'].rsplit('/', 1)[1]}.wav").exists()
    # inne nagranie: nowy wpis
    other = store.submit("extract", upload_named(tmp_path, "c.wav", b"other"), params(), wait=True)
    assert fake_models["separate"] == 2 and other.result["library_id"] != lib_id


def test_open_from_library_restores_last_settings_and_new_engine_is_kept(tmp_path, fake_models):
    store = lib_store(tmp_path)
    first = store.submit("extract", upload_named(tmp_path, "a.wav"), params(name="Song.wav"), wait=True)
    lib_id = first.result["library_id"]
    store.retranscribe(first, params(tuning=["D", "A", "D", "G"], engine="pyin"), wait=True)
    entry = store.library.entries()[0]
    assert entry["name"] == "Song.wav" and entry["settings"]["tuning"] == ["D", "A", "D", "G"]
    assert entry["settings"]["engine"] == "pyin" and entry["summary"]["notes"] == 3
    assert (tmp_path / "lib" / lib_id / "original.wav").read_bytes() == b"song-bytes"
    # nowy serwer (pusta pamięć), ten sam katalog biblioteki: obie analizy są na dysku
    fresh = jobs.JobStore(tmp_path / "cache2", library=Library(tmp_path / "lib"))
    for engine in ("crepe", "pyin"):
        job = fresh.open_library(lib_id, params(engine=engine), wait=True)
        assert job.state == "done", job.error
        assert job.result["name"] == "Song.wav" and job.result["library_id"] == lib_id
    assert fake_models["separate"] == 1 and len(fake_models["analyze"]) == 2  # crepe + pyin raz
    with pytest.raises(KeyError):
        fresh.open_library("0" * 24, params())


def test_unreadable_analysis_is_recomputed_from_stems(tmp_path, fake_models):
    store = lib_store(tmp_path)
    first = store.submit("extract", upload_named(tmp_path, "a.wav"), params(), wait=True)
    lib_id = first.result["library_id"]
    pkl = next((tmp_path / "lib" / lib_id).glob("*/analysis.pkl"))
    pkl.write_bytes(b"not a pickle")
    job = jobs.JobStore(tmp_path / "c2", library=Library(tmp_path / "lib")).open_library(lib_id, params(), wait=True)
    assert job.state == "done", job.error
    assert fake_models["separate"] == 1 and fake_models["analyze"][-1]["grid_reused"] is False


def test_library_limit_evicts_least_recently_opened(tmp_path, fake_models):
    store = lib_store(tmp_path)
    ids = []
    for i in range(3):
        job = store.submit("extract", upload_named(tmp_path, f"{i}.wav", bytes([i]) * 10), params(name=f"{i}.wav"), wait=True)
        ids.append(job.result["library_id"])
    sizes = {e["id"]: e["size"] for e in store.library.entries()}
    # limit na dwa utwory: znika najdawniej otwierany (pierwszy)
    store.library.set_limit((sizes[ids[1]] + sizes[ids[2]] + 100) / 1024 ** 3)
    assert [e["id"] for e in store.library.entries()] == [ids[2], ids[1]]
    assert store.library.delete(ids[1]) and not store.library.delete(ids[1])


def test_library_api(tmp_path, fake_models, monkeypatch):
    from fastapi.testclient import TestClient
    import server
    lib = Library(tmp_path / "lib")
    monkeypatch.setattr(server, "library", lib)
    monkeypatch.setattr(server, "jobs_store", jobs.JobStore(tmp_path / "cache", library=lib))
    client = TestClient(server.app, base_url="http://127.0.0.1:47831")
    r = client.post("/api/jobs", files={"file": ("My Song.wav", b"RIFFdata")},
                    data={"kind": "extract", "demucs_model": "htdemucs"})
    job_id = r.json()["job_id"]
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "error"):
            break
    assert job["state"] == "done", job["error"]
    listing = client.get("/api/library").json()
    entry = listing["entries"][0]
    assert entry["name"] == "My Song.wav" and listing["used"] > 0 and listing["limit"] > 0
    assert client.get(f"/api/library/{entry['id']}/original").content == b"RIFFdata"
    opened = client.post(f"/api/library/{entry['id']}/open", data={"tuning": "B,E,A,D,G"}).json()
    assert client.get(f"/api/jobs/{opened['job_id']}").status_code == 200
    assert client.delete(f"/api/library/{entry['id']}").status_code == 200
    assert client.post(f"/api/library/{entry['id']}/open").status_code == 404
    assert client.get("/api/library/../../etc/original").status_code == 404
    assert client.post("/api/library/limit", data={"limit_gb": "0.1"}).status_code == 400


def add_entry(lib, entry_id="a" * 24, name="Song.wav"):
    d = lib.root / entry_id
    d.mkdir(parents=True)
    (d / "original.wav").write_bytes(b"RIFFdata")
    library._write_json(d / "meta.json", {"id": entry_id, "name": name, "suffix": ".wav", "opened": 1})
    return entry_id


def test_library_is_closed_to_other_websites(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server
    lib = Library(tmp_path / "lib")
    monkeypatch.setattr(server, "library", lib)
    entry = add_entry(lib)
    client = TestClient(server.app, base_url="http://127.0.0.1:47831")
    for origin in ("https://evil.example", "null", "http://localhost.evil.example"):
        h = {"Origin": origin}
        assert client.get("/api/library", headers=h).status_code == 403
        assert client.get(f"/api/library/{entry}/original", headers=h).status_code == 403
        assert client.post(f"/api/library/{entry}/open", headers=h).status_code == 403
        assert client.post("/api/library/limit", data={"limit_gb": "0.5"}, headers=h).status_code == 403
        assert client.post(f"/api/library/{entry}/rename", data={"title": "x"}, headers=h).status_code == 403
        assert client.delete(f"/api/library/{entry}", headers=h).status_code == 403
    assert client.get("/api/library", headers={"Host": "evil.example:47831"}).status_code == 403
    assert lib.meta(entry) and not (lib.root / "settings.json").exists()
    # własny interfejs i lokalne narzędzia dalej działają, reszta API pozostaje otwarta
    for origin in ("http://127.0.0.1:47831", "http://localhost:3000"):
        assert client.get("/api/library", headers={"Origin": origin}).status_code == 200
    assert client.get("/api/library", headers={"Host": "localhost:8000"}).status_code == 200
    assert client.get("/health", headers={"Origin": "https://tool.example"}).status_code == 200
    assert client.delete(f"/api/library/{entry}", headers={"Origin": "http://127.0.0.1:47831"}).status_code == 200


def test_library_rename(tmp_path, fake_models, monkeypatch):
    """Tytuł przeżywa ponowne otwarcie, zmianę ustawień i separację innym modelem; nazwa pliku zostaje."""
    from fastapi.testclient import TestClient
    import server
    store = lib_store(tmp_path)
    song = lambda: upload_named(tmp_path, "a.wav")
    first = store.submit("extract", song(), params(name="Song.wav"), wait=True)
    lib_id, name = first.result["library_id"], first.result["name"]
    assert first.result["title"] is None
    monkeypatch.setattr(server, "library", store.library)
    client = TestClient(server.app, base_url="http://127.0.0.1:47831")
    url = f"/api/library/{lib_id}/rename"
    assert client.post(url, data={"title": "  Żółć\n vol. 2 / demo "}).json()["title"] == "Żółć vol. 2 / demo"
    for bad in ("", "  \t ", "x" * 201):
        assert client.post(url, data={"title": bad}).status_code in (400, 422)
    assert client.post(f"/api/library/{'0' * 24}/rename", data={"title": "x"}).status_code == 404
    assert client.post("/api/library/zly-numer/rename", data={"title": "x"}).status_code == 404
    jobs_after = [store.open_library(lib_id, params(), wait=True), store.retranscribe(first, params(slider=60), wait=True),
                  store.submit("extract", song(), params(name="Song.wav", demucs_model="htdemucs_ft"), wait=True)]
    for job in jobs_after:
        assert job.state == "done" and job.result["title"] == "Żółć vol. 2 / demo"
    entry = client.get("/api/library").json()["entries"][0]
    assert entry["title"] == "Żółć vol. 2 / demo" and entry["name"] == name


def test_library_keeps_any_file_name(tmp_path, monkeypatch):
    """Windows zapisuje tekst w stronie kodowej systemu, gdy nie podać kodowania."""
    real = Path.write_text
    monkeypatch.setattr(Path, "write_text",
                        lambda self, data, encoding=None, **k: real(self, data, encoding=encoding or "cp1250", **k))
    lib = Library(tmp_path / "lib")
    assert lib.meta(add_entry(lib, name="東京 – żółć.mp3"))["name"] == "東京 – żółć.mp3"


def test_interrupted_store_leaves_nothing_behind(tmp_path, monkeypatch):
    lib = Library(tmp_path / "lib")
    src = tmp_path / "song.wav"
    src.write_bytes(b"RIFFdata")

    def full_disk(*a):
        raise OSError("No space left on device")
    monkeypatch.setattr(separation, "save_wav", full_disk)
    wav = np.zeros((2, 100), np.float32)
    with pytest.raises(OSError):
        lib.store("b" * 24, "song.wav", src, "htdemucs", SR, wav, wav, None, {}, False)
    assert not (lib.root / ("b" * 24)).exists()
