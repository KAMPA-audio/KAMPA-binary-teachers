# KAMPA binary teachers

English | [한국어](README.ko.md)

Training code, data lists, clip provenance and stored results of the eight binary teachers used by
[KAMPA](https://github.com/KAMPA-audio/KAMPA). Each teacher decides whether a three-second, 16 kHz mono clip
belongs to one named sound or to `others`. KAMPA keeps the eight teachers fixed and combines their scores into
pseudo-labels for its nine-class student.

Su Jin Ahn, Haeng Woon Kim, Ji Su Park (manuscript in preparation)

## Teachers

| Teacher | Target sound | Train (target / others) | Validation (target / others) | Test (target / others) |
|---|---|---|---|---|
| [B_T_1](B_T_1/) | `heavy_impact` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_2](B_T_2/) | `dragging` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_3](B_T_3/) | `construction` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_4](B_T_4/) | `machine_noise` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_5](B_T_5/) | `speech` (adult speech and TV) | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_6](B_T_6/) | `water_toilet` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_7](B_T_7/) | `water_shower` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_8](B_T_8/) | `dog_bark` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |

In file names and index files the class `speech` appears as `talking`.

Each teacher has two versions:

- mn10 teacher: EfficientAT mn10 (AudioSet pre-trained) with a binary head, fed the whole 3 s clip. KAMPA uses
  these teachers. Training code: `teacher_mn10/`.
- Segment teacher (B0): scores five 1.01 s segments of the clip and averages their probabilities. KAMPA's
  teacher gate compares the mn10 teachers against it. Training code: `model/run_teachers.py --recipe run3`.

## Results

Validation split of each teacher (430 clips), decision threshold 0.5. Precision, recall and F1 are macro averages
over the two classes. "Pooled val AUC" scores the teacher's own validation set together with the 1,505 validation
target clips of the other seven teachers, all counted as `others`.

| Teacher | Target | mn10 Accuracy | mn10 Macro Precision | mn10 Macro Recall | mn10 Macro F1 | Pooled val AUC | B0 Accuracy | B0 Macro Precision | B0 Macro Recall | B0 Macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| B_T_1 | heavy_impact | 0.9721 | 0.9725 | 0.9721 | 0.9721 | 0.9989 | 0.9814 | 0.9816 | 0.9814 | 0.9814 |
| B_T_2 | dragging | 0.9395 | 0.9451 | 0.9395 | 0.9393 | 0.9915 | 0.9093 | 0.9097 | 0.9093 | 0.9093 |
| B_T_3 | construction | 0.9698 | 0.9699 | 0.9698 | 0.9698 | 0.9985 | 0.9558 | 0.9563 | 0.9558 | 0.9558 |
| B_T_4 | machine_noise | 0.9442 | 0.9461 | 0.9442 | 0.9441 | 0.9871 | 0.8977 | 0.8980 | 0.8977 | 0.8977 |
| B_T_5 | speech | 0.8744 | 0.8958 | 0.8744 | 0.8727 | 0.9926 | 0.8791 | 0.8900 | 0.8791 | 0.8782 |
| B_T_6 | water_toilet | 0.9837 | 0.9840 | 0.9837 | 0.9837 | 0.9996 | 0.9651 | 0.9654 | 0.9651 | 0.9651 |
| B_T_7 | water_shower | 0.9907 | 0.9907 | 0.9907 | 0.9907 | 0.9992 | 0.9651 | 0.9663 | 0.9651 | 0.9651 |
| B_T_8 | dog_bark | 0.9698 | 0.9698 | 0.9698 | 0.9698 | 0.9945 | 0.9512 | 0.9523 | 0.9512 | 0.9511 |

Each value comes from the files the run wrote: `B_T_<n>/plots/mn10_teacher_eval_*.json` (mn10 teacher) and the
closing JSON block of `B_T_<n>/logFiles/b0_teacher_*.log` (segment teacher).
[`results/teacher_summary.csv`](results/teacher_summary.csv) adds clip counts, the epoch kept, the gate verdict,
the mean share of other teachers' validation targets that each mn10 teacher claims as its own sound, and the SHA-256
of the index file each run used. The gate verdict is a pass when the mn10 teacher's accuracy on its 2,000 training
clips, scored without SpecAugment, reaches a fixed reference measured on the same clips with an earlier segment
teacher (`REF_RUN3_TRAIN_ACC` in `teacher_mn10/evaluate.py`), and re-estimating BatchNorm statistics changes its
validation accuracy by at most 0.02.

### Training setup (mn10 teacher)

Adam, learning rate 1e-4, weight decay 1e-4, 16 clips per batch, ReduceLROnPlateau (factor 0.5, patience 3),
early stopping after 10 epochs without improvement of the validation loss, at most 80 epochs, SpecAugment, seed 42.
The checkpoint with the highest pooled val AUC is kept. Training ran on Google Colab with an NVIDIA L4 GPU
(Python 3.13, PyTorch 2.11).

## Repository layout

| Path | Content |
|---|---|
| `B_T_<n>/teacher_mn10/` | mn10 teacher: data loading, model, training loop, evaluation and gate verdict |
| `B_T_<n>/model/`, `vild/`, `shared_vild/`, `utils/` | Segment teacher (B0): `model/run_teachers.py` runs `model/teacher_train.py` and `model/eval_teacher.py`; the other folders hold the model, parser and configuration code |
| `B_T_<n>/model/run_all.py`, `train.py`, `student_train_distillation.py`, `extraction/` | An earlier student pipeline kept with the code. Its first step (`preprocessing/fix_audio_length.py`) rewrites the audio files in place, which changes their SHA-256 |
| `B_T_<n>/preprocessing/` | Tools that cut, augment, index and check the teacher's clips |
| `B_T_<n>/third_party/efficientat/` | EfficientAT mn10 model code (MIT License, see its LICENSE) |
| `B_T_<n>/tests/` | Learning-free checks of helper functions in `model/teacher_train.py` (`python tests/verify_teacher_contract.py`) |
| `B_T_<n>/notebooks/train_teacher.ipynb` | Colab runbook that trains both versions (Korean comments) |
| `B_T_<n>/dataset_index_*.csv` | Index file read by the code: `path,label` |
| `B_T_<n>/data_release_*.json` | SHA-256 of every audio clip of the teacher |
| `B_T_<n>/data/provenance.csv` | One row per clip: source collection, original recording, cut position, augmentation, signal statistics, SHA-256 |
| `B_T_<n>/plots/`, `B_T_<n>/logFiles/` | Stored outputs of the runs behind the results above |
| `results/` | Summary table of the eight teachers |
| `scripts/` | `download_weights.sh`, `link_code_names.sh`, `set_data_root.py` |

## Setup

Linux with bash, `curl` and `unzip`. The scripts create symbolic links, and the segment teacher calls `os.sync()`.
Python 3.8, with versions pinned for local CPU runs (on macOS, drop the `+cpu` suffixes in `requirements.txt`).

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip wheel setuptools
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Weights

The trained teachers are published with KAMPA
([Release v1.0.0](https://github.com/KAMPA-audio/KAMPA/releases/tag/v1.0.0)): the eight mn10 teachers and the
16 files of the segment teachers.

```bash
bash scripts/download_weights.sh
```

This places each teacher's files in `B_T_<n>/model/`, copies the EfficientAT mn10 AudioSet weights
(`mn10_as_mAP_471.pt`, EfficientAT release v0.0.1) to `B_T_<n>/weights/`, and checks every file's SHA-256.

## Data

This repository contains no audio. [`data/README.md`](data/README.md) lists the source collections with their
terms, explains the columns of `B_T_<n>/data/provenance.csv`, and describes how to rebuild the clips. Rebuilt clips go to
`B_T_<n>/data/train/`, `B_T_<n>/data/val/` and `B_T_<n>/data/test/`, and can be checked against
`B_T_<n>/data_release_*.json`.

## Training a teacher

The code reads the other teachers' validation clips for the pooled val AUC, and it finds the other teacher folders
under their code identifiers (table below). Create those links once:

```bash
bash scripts/link_code_names.sh
```

Then, from a teacher folder, with `<id>` taken from the table below:

```bash
cd B_T_1
python -m teacher_mn10.train_teacher --mark_version <id> --overfit_check 64   # small-batch overfit check before training
python -m teacher_mn10.train_teacher --mark_version <id>                      # mn10 teacher, then the gate verdict
python model/run_teachers.py --mark_version <id> --recipe run3                # segment teacher (B0)
```

The segment teacher opens the paths in the index files as written, and these start with the Colab location used
for the experiments (`/content/drive/MyDrive/NewProject/codes/experiments/<folder>/data/...`). Outside that layout,
point them at this repository before training the segment teacher:

```bash
python scripts/set_data_root.py    # rewrites B_T_<n>/dataset_index_*.csv; git checkout restores them
```

The SHA-256 of the index file is part of each run's provenance. After this rewrite, newly trained teachers (mn10 and
B0) record a `dataset_index_sha256` that differs from `results/teacher_summary.csv` and `data_release_*.json`, and the
notebook stops at its index check.

Training writes to the same file names as the stored results and the downloaded weights: it replaces
`model/mn10_teacher_<id>.pt`, `model/best_teacher_*_<id>.pth` and the files in `plots/`. `git checkout -- B_T_<n>/plots`
restores the stored outputs and `bash scripts/download_weights.sh` the released weights. For a quick run of the mn10
teacher, add `--max_clips 32 --epochs 1`. Its files carry the suffix `_smoke`.

The mn10 teacher stops on NVIDIA Blackwell GPUs (compute capability 10.x and 12.x), where a reduction produced
wrong values in our experiments. Use another GPU or `--device cpu` there. The segment teacher loads the sentence encoder
`all-MiniLM-L6-v2` from the Hugging Face Hub on first use.

`notebooks/train_teacher.ipynb` runs the same commands on the Colab layout of the experiments: folders named after
the code identifiers under `/content/drive/MyDrive/NewProject/codes/experiments/`, with KAMPA next to them and a
Hugging Face cache in `/content/drive/MyDrive/NewProject/hf_cache/`.

To use retrained teachers in KAMPA, run KAMPA's `model/import_teachers.py --kind mn10 --source_root <this repository>`
after creating the links.

## Code identifiers

The code, file names and stored outputs use a working identifier for each teacher. It is passed as
`--mark_version` and appears in names such as `dataset_index_<id>.csv`, `mn10_teacher_<id>.pt` and in KAMPA's
teacher manifests.

| Teacher | `<id>` |
|---|---|
| B_T_1 | `mark4.1` |
| B_T_2 | `mark4.2` |
| B_T_3 | `mark4.3` |
| B_T_4 | `mark4.4` |
| B_T_5 | `mark4.5` |
| B_T_6 | `mark4.6` |
| B_T_7 | `mark4.7` |
| B_T_8 | `mark4.8` |

## License

PolyForm Noncommercial License 1.0.0, see [LICENSE](LICENSE). The EfficientAT code under
`B_T_<n>/third_party/efficientat/` keeps its MIT License. The audio collections have their own terms
(see [`data/README.md`](data/README.md)).

## Citation

See [CITATION.cff](CITATION.cff).
