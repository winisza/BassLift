# Uczenie BassNet

BassNet (`basslift/bassnet.py`, wagi `basslift/bassnet.pt`) to domyślny silnik rozpoznawania nut. Aplikacja nie
potrzebuje niczego z tego katalogu — jest tu po to, żeby sieć dało się odtworzyć i poprawić.

## Dane

| Zbiór | Co to jest | Licencja | Rola |
|---|---|---|---|
| `synth`, `synth_b`, `synth_c` | 5000 linii z `sequencer.py`: struna liczona fizycznie (`string_model.py`), próbki, soundfont | patrz niżej | uczenie |
| `slakh_train` | bas i podkład z 218 utworów [Slakh2100](https://zenodo.org/records/7717249) (bez Track00001–20) | CC BY 4.0 | uczenie |
| `filo_train` | 31 nagrań z [FiloBass](https://zenodo.org/records/10069709) (kontrabas, prawdziwe utwory) | CC BY 4.0 | uczenie |
| `sep_train` | 39 fragmentów Slakha po prawdziwej separacji BS-RoFormer | CC BY 4.0 | uczenie |
| `filo_val`, `slakh_val`, `sep_val`, `synth_test` | 4 nagrania, 4 utwory, 8 fragmentów po separacji, 40 linii (biblioteki spoza uczenia) | jw. | walidacja |
| `filo_test` | 13 nagrań basistów, których nie ma w uczeniu | CC BY 4.0 | test |
| BabySlakh, IDMT-SMT-Bass-Single-Track | patrz `eval/evaluate.py` | CC BY 4.0 / CC BY-NC-ND 4.0 | tylko test |

IDMT ma licencję bez utworów zależnych, więc nie wolno na nim uczyć — służy wyłącznie do pomiaru.

Brzmienia w `synth.py`: Karoryfer (Growlybass, Pastabass, Meatbass, Fashionbass), D. Smolken Rubner bass, FreePats
(Electric Bass YR, Synth Bass 1 i 2), PBF — wszystkie CC0 / bez opłat, z GitHuba do `eval/data/samples/`; FluidR3 GM
(MIT, pakiet `fluid-soundfont-gm`). Mapy Karoryfera są o oktawę wyżej, niż próbki brzmią — `LIB_SHIFT` to poprawia.

## Odtworzenie

```bash
sudo apt-get install fluidsynth fluid-soundfont-gm
.venv/bin/python train/synth.py --out eval/data/train/synth --songs 2600 --seed 1
.venv/bin/python train/synth.py --out eval/data/train/synth_b --songs 1400 --seed 2
.venv/bin/python train/synth.py --out eval/data/train/synth_c --songs 1000 --seed 3 --styles funk,slap,walking,melodic,sixteenths
.venv/bin/python train/synth.py --out eval/data/train/synth_test --songs 40 --seed 9 --held-out
.venv/bin/python train/prepare_filobass.py "<FiloBass ISMIR Publication>" eval/data/train
.venv/bin/python train/prepare_slakh.py <katalog ze stream_slakh.py> eval/data/train
.venv/bin/python train/separate_clips.py eval/data/train 47 40
# wagi w repozytorium: 0,4 h + 2,3 h + 0,85 h na 3–4 rdzeniach CPU
.venv/bin/python train/train.py --hours 0.4 --sets synth:1,filo_train:0.6,slakh_train:1.4 --out eval/data/train/run0
.venv/bin/python train/train.py --hours 2.3 --sets synth:0.8,synth_b:0.7,filo_train:0.8,slakh_train:1.5 \
    --init eval/data/train/run0/last.pt --out eval/data/train/run1
.venv/bin/python train/train.py --hours 0.85 --lr 1.2e-3 --init eval/data/train/run1/last.pt --out eval/data/train/run2 \
    --sets synth:0.4,synth_b:0.5,synth_c:0.8,filo_train:0.8,slakh_train:1.3,sep_train:0.35
.venv/bin/python train/tune_decoder.py eval/data/train/run2/last.pt   # próg, koszt zmiany, pewność
cp eval/data/train/run2/last.pt basslift/bassnet.pt
```

Na 4 rdzeniach CPU krok (96 s dźwięku) trwa ~2 s; po 25 minutach model wyprzedza CREPE. Ustaw `OMP_NUM_THREADS=1`
dla `synth.py` — inaczej procesy walczą o rdzenie i trwa to wielokrotnie dłużej.
