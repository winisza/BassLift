"""Test dymny okna aplikacji — pełna ekstrakcja przez prawdziwe UI, zapis plików i schowek.

Działa także w zbudowanej aplikacji (bez okien dialogowych, schowek przywracany):
    BASSLIFT_SMOKETEST=/tmp/wynik.json BassLift.app/Contents/MacOS/BassLift
albo z repo: python scripts/desktop_smoketest.py wynik.json
"""
import json
import os
import subprocess
import time
from pathlib import Path

# 10 s linii basu (E1/A1/D2, ósemki, 120 BPM) + stopa na ćwierćnutach — WAV generowany w stronie
MAKE_WAV = r"""
(() => {
  const sr = 44100, n = sr * 10, pcm = new Int16Array(n);
  const pitches = [28, 28, 33, 33, 38, 38, 33, 28];
  for (let k = 0; k < 40; k++) {
    const f = 440 * Math.pow(2, (pitches[k % 8] - 69) / 12), t0 = Math.floor((0.25 + k * 0.25) * sr);
    for (let i = 0; i < sr * 0.22 && t0 + i < n; i++) {
      const t = i / sr, env = Math.exp(-t * 6);
      pcm[t0 + i] += 9000 * env * (Math.sin(2 * Math.PI * f * t) + 0.5 * Math.sin(4 * Math.PI * f * t));
    }
    if (k % 2 === 0) for (let i = 0; i < sr * 0.1 && t0 + i < n; i++) {
      const t = i / sr; pcm[t0 + i] += 7000 * Math.exp(-t * 30) * Math.sin(2 * Math.PI * (50 + 60 * Math.exp(-t * 40)) * t);
    }
  }
  const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); w(8, 'WAVEfmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, n * 2, true);
  new Int16Array(buf, 44).set(pcm);
  const dt = new DataTransfer(); dt.items.add(new File([buf], 'smoketest.wav', { type: 'audio/wav' }));
  const inp = document.getElementById('fileInput'); inp.files = dt.files; inp.dispatchEvent(new Event('change'));
  document.getElementById('transcriptionEngine').value = 'bassnet';
  document.getElementById('runBtn').click();
  return 'started';
})()
"""


SET_VIEW = """(() => { const box = document.getElementById('repeatsToggle');
  setScoreView('%s'); if (box.checked !== %s) box.click(); })()"""


def run(window, out: Path, save_dir: Path):
    """Klika po UI w oknie aplikacji i zapisuje raport JSON; na koniec zamyka okno."""
    js = window.evaluate_js
    report, t0, prefs = {}, time.time(), None
    try:
        while js("document.readyState") != "complete" or not js("!!(window.pywebview && window.pywebview.api)"):
            time.sleep(0.2)
        time.sleep(1.0)  # checkBackend
        # trwałość ustawień między uruchomieniami: wartość zapisana przez poprzedni test
        report["pref_from_previous_run"] = js("localStorage.getItem('basslift_smoketest')")
        js(f"localStorage.setItem('basslift_smoketest', '{int(time.time())}')")
        report["backend_hidden"] = js("getComputedStyle(document.getElementById('backendSection')).display === 'none'")
        report["start"] = js(MAKE_WAV)
        stages = []
        while time.time() - t0 < 240:
            label = js("(document.querySelector('#stepList .step.active span') || {}).textContent || ''")
            if label and (not stages or stages[-1] != label.split(' · ')[0]):
                stages.append(label.split(' · ')[0])
            if js("document.getElementById('tabOutput').classList.contains('show')"):
                break
            time.sleep(0.5)
        report["seconds"] = round(time.time() - t0, 1)
        report["stages"] = stages
        report["error"] = js("document.getElementById('errorBox').textContent")
        # po wyniku: przeglądarka wczytuje czcionkę dopiero, gdy ekran jej używa
        report["fonts_ok"] = js("document.fonts.check('16px \"DM Sans\"') && document.fonts.check('16px \"Space Mono\"')")
        report["song_header"] = js("['songTitle', 'tabMeta', 'tabWarn'].map(id => document.getElementById(id).textContent)")
        # zbudowana aplikacja ma tu ustawienia użytkownika: na czas testu TAB ze wszystkimi taktami, na koniec z powrotem
        prefs = js("[scoreView, document.getElementById('repeatsToggle').checked]")
        js(SET_VIEW % ("tab", "false"))
        tab = js("tabData") or ""
        report["tab_first_lines"] = tab.splitlines()[:6]
        # tabulatura graficzna: numer progu dla każdej nuty, łamanie wierszy przy zmianie okna
        report["svg_frets"] = js("document.querySelectorAll('#tabView .t-fret').length")
        report["tab_notes"] = js("tabDataView ? tabDataView.notes.length : 0")
        systems = lambda: js("document.querySelectorAll('#tabView .t-num').length")
        wide = systems()
        window.resize(960, 700)
        time.sleep(1.0)
        report["systems_wide_narrow"] = [wide, systems()]
        report["page_scrolls"] = js("document.documentElement.scrollHeight > innerHeight")
        window.resize(1280, 820)
        time.sleep(0.5)

        # zapis nutowy: główka dla każdej części nuty (łuki), potem z powrotem TAB
        report["staff_heads_pieces"] = js("""(() => { setScoreView('staff');
          const r = [document.querySelectorAll('#tabView .s-head').length,
                     tabDataView.notes.reduce((a, n) => a + n.pieces.length, 0)];
          setScoreView('tab'); return r; })()""")
        # przełączenie na „Wokal + Instrumental” i z powrotem nie kasuje transkrypcji
        js("document.querySelector('.mode-tab[data-mode=\"vocal\"]').click()")
        time.sleep(0.3)
        js("document.querySelector('.mode-tab[data-mode=\"bass\"]').click()")
        time.sleep(0.5)
        report["result_kept_after_mode_switch"] = js(
            "document.getElementById('tabOutput').classList.contains('show') && document.querySelectorAll('#tabView .t-fret').length")
        # „Nowy utwór” nie kasuje wyniku, a zmiana stroju na tym ekranie go nie przelicza
        report["new_song_keeps_result"] = js("""(() => { const before = tuningNotes.join(',');
          document.getElementById('newBtn').click();
          const start = screenNow();
          setTuning(['D', 'A', 'D', 'G']);
          document.querySelector('.back-btn').click();
          return [start, screenNow(), tuningNotes.join(',') === before]; })()""")
        # odtwarzacz: ścieżki, przewinięcie z kursorem, odtwarzanie (wyciszone)
        report["player_tracks"] = js("Object.keys(playerTracks)")
        js("seekTo(beatToTime(4))")
        time.sleep(1.0)
        report["player_seek_ok"] = js("Math.abs(player.currentTime - beatToTime(4)) < 0.05")
        js("player.muted = true; player.play()")
        time.sleep(1.5)
        report["player_played"] = js("player.currentTime > beatToTime(4) + 0.5")
        js("player.pause(); player.muted = false")
        # zapis przewija się za kursorem (niski panel: widać jeden system)
        js("""(() => { const v = document.getElementById('tabView'); v.style.flex = 'none'; v.style.height = '170px';
          v.scrollTop = 0; seekTo(beatToTime((scoreLayout.bars.filter(b => b.sys === 0).length) * scoreLayout.beatsPerBar) - 0.4);
          player.muted = true; player.play(); })()""")
        time.sleep(2.0)
        report["score_follows_playback"] = js("""(() => { const v = document.getElementById('tabView').getBoundingClientRect(),
          c = document.getElementById('playCursor').getBoundingClientRect();
          return [scoreLayout.systems.length > 1, document.getElementById('tabView').scrollTop > 20, c.top >= v.top - 1 && c.bottom <= v.bottom + 1]; })()""")
        js("""(() => { const v = document.getElementById('tabView'); player.pause(); player.muted = false; v.style.flex = v.style.height = ''; })()""")
        # repetycje: [takty w zapisie, takty utworu, napisy], po wyłączeniu wszystkie nuty wracają
        report["repeats"] = js("""(() => { const box = document.getElementById('repeatsToggle'), was = box.checked;
          const set = on => { if (box.checked !== on) box.click(); };
          set(true);
          const r = [scoreLayout.bars.length, tabDataView.bars, [...document.querySelectorAll('#tabView .t-rep')].map(x => x.textContent)];
          set(false);
          r.push(document.querySelectorAll('#tabView .t-fret').length === tabDataView.notes.length);
          set(was); return r; })()""")

        # strój z listy: 5 strun przelicza TAB (bez nowej separacji), potem powrót do stroju sprzed testu
        def wait_strings(notes):
            want = json.dumps(",".join(notes))
            for _ in range(75):
                time.sleep(0.2)
                if js(f"!retranscribeRunning && tabDataView.strings.slice().reverse().join(',') === {want}"):
                    return True
            return False
        tuning_before = js("tuningNotes.slice()")
        js("(() => { const s = document.getElementById('tuningPreset'); s.value = 'std5'; s.dispatchEvent(new Event('change')); })()")
        report["tuning_5_strings"] = wait_strings(["B", "E", "A", "D", "G"]) and js(
            "[tabDataView.strings.join(' '), document.querySelectorAll('#tuningStrings input').length]")
        js(f"setTuning({json.dumps(tuning_before)})")
        report["tuning_restored"] = wait_strings(tuning_before) and js("tabData") == tab

        # biblioteka (osobny katalog testu): utwór jest na liście i otwiera się z niej bez separacji
        js("loadLibrary()")
        time.sleep(0.5)
        report["library_entries"] = js("library.entries.map(e => e.name)")
        # zmiana nazwy dwuklikiem: [pole z zaznaczoną nazwą, nagłówek, lista, nazwa pliku w bibliotece]
        report["rename"] = [js("""(() => { document.getElementById('songTitle').dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
          const i = document.activeElement, r = i.className === 'name-input' && i.selectionEnd === i.value.length;
          i.value = 'Próba / 2.0'; i.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); return r; })()""")]
        time.sleep(0.5)
        js("loadLibrary()")
        time.sleep(0.5)
        report["rename"] += js("""[document.getElementById('songTitle').textContent, document.querySelector('.lib-name').textContent,
          library.entries[0].name]""")
        js("window.__libT = performance.now(); window.__libDone = false; "
           "openFromLibrary(library.entries[0]).then(() => { window.__libT = performance.now() - window.__libT; window.__libDone = true; })")
        for _ in range(100):
            time.sleep(0.1)
            if js("window.__libDone"):
                break
        report["library_open_seconds"] = round(js("window.__libT") / 1000, 2)
        report["library_same_tab"] = js("tabData") == tab and js("document.getElementById('errorBox').textContent") == ""

        # z Findera aplikacja startuje bez LANG — pbpaste oddałby wtedy MacRoman zamiast UTF-8
        env = {**os.environ, "LANG": "en_US.UTF-8"}
        before = subprocess.run(["pbpaste"], capture_output=True, env=env).stdout
        for btn in ("downloadTabBtn", "downloadMidiBtn", "downloadMusicXmlBtn", "downloadBassBtn",
                    "downloadBackingBtn", "copyBtn"):
            js(f"document.getElementById('{btn}').click()")
            time.sleep(1.0)
        report["clipboard_has_tab"] = subprocess.run(["pbpaste"], capture_output=True, env=env).stdout == tab.encode()
        subprocess.run(["pbcopy"], input=before, env=env)  # przywróć schowek (bajt w bajt)
        report["saved"] = {p.name: p.stat().st_size for p in save_dir.iterdir()}
    except Exception as e:  # raport zamiast wiszącego okna
        report["exception"] = repr(e)
    if prefs:
        js(SET_VIEW % (prefs[0], json.dumps(prefs[1])))
        report["prefs_restored"] = js("[localStorage.getItem('basslift_view'), !!localStorage.getItem('basslift_repeats')]") == prefs
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    window.destroy()
