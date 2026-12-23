# B_T_5: speech teacher

English | [한국어](README.ko.md)

This binary teacher decides whether a 3 s, 16 kHz mono clip is `speech` (named `talking` in file names and index files) or `others`. It is one of the eight
[KAMPA binary teachers](../README.md).

## Data

| Split | speech | others |
|---|---|---|
| train | 1,000 (500 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

The clips come from `sins_eval` (920), `aihub` (643), `chime6` (330), `fsd50k` (322), `sins` (243), `chime_home` (219), `esc50` (117), `snu_b36_50e` (28), `clotho` (14), `bedavin` (12), `bbc` (12). [`data/provenance.csv`](data/provenance.csv) gives the provenance of each
clip, `data_release_*.json` the SHA-256 of each clip, and `dataset_index_*.csv` the index read by the code.

## Results (validation, 430 clips, threshold 0.5)

| Teacher | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.8744 | 0.8958 | 0.8744 | 0.8727 |

The teacher reaches a pooled val AUC of 0.9926 with the checkpoint from epoch 11 and passed its post-training check
for under-training and BatchNorm stability. The run stored `plots/mn10_teacher_eval_*.json`,
`plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png` and `plots/teacher_data_release_*.json`, and the
training logs are in `logFiles/`.

## Running

The [top-level README](../README.md#training-a-teacher) describes the weights, the links and the training commands.
`notebooks/train_teacher.ipynb` is the Colab runbook of this teacher, and `notebooks/train_teacher_en.ipynb` is its
English version.
