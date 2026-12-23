# KAMPA binary teachers

English | [한국어](README.ko.md)

This repository holds the training code, data lists, clip provenance and stored results of the eight binary teachers
used by [KAMPA](https://github.com/KAMPA-audio/KAMPA). Each teacher decides whether a three-second, 16 kHz mono clip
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

Each teacher is an EfficientAT mn10 model pre-trained on AudioSet with a binary head, and it sees the whole 3 s clip.
The training code is in `teacher_mn10/`.

## Results

The table gives the results on the validation split of each teacher (430 clips) at a decision threshold of 0.5.
Precision, recall and F1 are macro averages over the two classes. The pooled val AUC scores the teacher's own
validation set together with the 1,505 validation target clips of the other seven teachers, which count as `others`.

| Teacher | Target | Accuracy | Macro Precision | Macro Recall | Macro F1 | Pooled val AUC |
|---|---|---|---|---|---|---|
| B_T_1 | heavy_impact | 0.9721 | 0.9725 | 0.9721 | 0.9721 | 0.9989 |
| B_T_2 | dragging | 0.9395 | 0.9451 | 0.9395 | 0.9393 | 0.9915 |
| B_T_3 | construction | 0.9698 | 0.9699 | 0.9698 | 0.9698 | 0.9985 |
| B_T_4 | machine_noise | 0.9442 | 0.9461 | 0.9442 | 0.9441 | 0.9871 |
| B_T_5 | speech | 0.8744 | 0.8958 | 0.8744 | 0.8727 | 0.9926 |
| B_T_6 | water_toilet | 0.9837 | 0.9840 | 0.9837 | 0.9837 | 0.9996 |
| B_T_7 | water_shower | 0.9907 | 0.9907 | 0.9907 | 0.9907 | 0.9992 |
| B_T_8 | dog_bark | 0.9698 | 0.9698 | 0.9698 | 0.9698 | 0.9945 |

Each value comes from `B_T_<n>/plots/mn10_teacher_eval_*.json`, which the run wrote.
[`results/teacher_summary.csv`](results/teacher_summary.csv) adds the clip counts, the epoch kept, the mean share of
the other teachers' validation targets that each teacher claims as its own sound, and the SHA-256 of the index file
each run used.

### Training setup

We trained each teacher with Adam (learning rate 1e-4, weight decay 1e-4) on batches of 16 clips, with
ReduceLROnPlateau (factor 0.5, patience 3), SpecAugment and seed 42. Training stops after 10 epochs without
improvement of the validation loss or after 80 epochs, and the checkpoint with the highest pooled val AUC is kept.
Training ran on Google Colab with an NVIDIA L4 GPU (Python 3.13, PyTorch 2.11).

## Repository layout

| Path | Content |
|---|---|
| `B_T_<n>/teacher_mn10/` | Teacher training code for data loading, the model, the training loop and evaluation |
| `B_T_<n>/preprocessing/` | Tools that cut, augment, index and check the teacher's clips |
| `B_T_<n>/third_party/efficientat/` | EfficientAT mn10 model code (MIT License, see its LICENSE) |
| `B_T_<n>/notebooks/train_teacher.ipynb`, `train_teacher_en.ipynb` | Colab runbook of the teacher training in Korean and English |
| `B_T_<n>/dataset_index_*.csv` | Index file read by the code, with the columns `path,label` |
| `B_T_<n>/data_release_*.json` | SHA-256 of each audio clip of the teacher |
| `B_T_<n>/data/provenance.csv` | One row per clip with the source collection, original recording, cut position, augmentation, signal statistics and SHA-256 |
| `B_T_<n>/plots/`, `B_T_<n>/logFiles/` | Stored outputs of the runs behind the results above |
| `results/` | Summary table of the eight teachers |
| `scripts/` | `download_weights.sh`, `link_code_names.sh` |

## Setup

The scripts need Linux with bash, `curl` and `unzip`, because they create symbolic links. The code runs on
Python 3.8, and `requirements.txt` pins the package versions for local CPU runs. On macOS, drop the `+cpu` suffixes
in `requirements.txt`.

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip wheel setuptools
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Weights

The trained teachers are published with KAMPA in
[Release v1.0.0](https://github.com/KAMPA-audio/KAMPA/releases/tag/v1.0.0).

```bash
bash scripts/download_weights.sh
```

The script places the files of each teacher in `B_T_<n>/model/`, copies the EfficientAT mn10 AudioSet weights
(`mn10_as_mAP_471.pt`, EfficientAT release v0.0.1) to `B_T_<n>/weights/`, and checks the SHA-256 of each file.

## Data

The repository contains no audio. [`data/README.md`](data/README.md) lists the source collections with their terms,
explains the columns of `B_T_<n>/data/provenance.csv`, and describes how to rebuild the clips. Rebuilt clips go to
`B_T_<n>/data/train/`, `B_T_<n>/data/val/` and `B_T_<n>/data/test/`, and `B_T_<n>/data_release_*.json` lets you check
them.

## Training a teacher

The code reads the validation clips of the other teachers to compute the pooled val AUC, and it finds the other
teacher folders under their code identifiers. Before the first training, create these links with

```bash
bash scripts/link_code_names.sh
```

Then run the training from a teacher folder, with `<id>` taken from the table under Code identifiers.

```bash
cd B_T_1
python -m teacher_mn10.train_teacher --mark_version <id> --overfit_check 64   # small-batch overfit check before training
python -m teacher_mn10.train_teacher --mark_version <id>                      # training, then evaluation
```

Training writes to the file names of the stored results and the downloaded weights, so it replaces
`model/mn10_teacher_<id>.pt` and the files in `plots/`. `git checkout -- B_T_<n>/plots` restores the stored outputs,
and `bash scripts/download_weights.sh` restores the released weights. For a quick run, add
`--max_clips 32 --epochs 1`, which writes files with the suffix `_smoke`.

The mn10 teacher stops on NVIDIA Blackwell GPUs (compute capability 10.x and 12.x), because a reduction on these GPUs
gave wrong values in our runs. On such a GPU, use `--device cpu` or another GPU.

`notebooks/train_teacher.ipynb` and its English version `notebooks/train_teacher_en.ipynb` run the same commands on the
Colab layout of the experiments, in which folders named
after the code identifiers sit under `/content/drive/MyDrive/NewProject/codes/experiments/` next to KAMPA.

To use retrained teachers in KAMPA, create the links and run KAMPA's
`model/import_teachers.py --kind mn10 --source_root <this repository>`.

## Code identifiers

The code, the file names and the stored outputs use a working identifier for each teacher. The identifier is passed
as `--mark_version` and appears in names such as `dataset_index_<id>.csv` and `mn10_teacher_<id>.pt` and in the
teacher manifests of KAMPA.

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

The code is released under the PolyForm Noncommercial License 1.0.0 ([LICENSE](LICENSE)). The EfficientAT code under
`B_T_<n>/third_party/efficientat/` keeps its MIT License, and the audio collections have their own terms
(see [`data/README.md`](data/README.md)).

## Citation

[CITATION.cff](CITATION.cff) gives the citation.
