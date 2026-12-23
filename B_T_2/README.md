# B_T_2: dragging teacher

English | [한국어](README.ko.md)

This binary teacher decides whether a 3 s, 16 kHz mono clip is `dragging` or `others`. It is one of the eight
[KAMPA binary teachers](../README.md).

## Data

| Split | dragging | others |
|---|---|---|
| train | 1,000 (500 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

The clips come from `aihub` (1,973), `fsd50k` (436), `snu_b36_50e` (218), `esc50` (125), `sins` (36), `voices` (22), `chime_home` (14), `bedavin` (12), `bbc` (12), `clotho` (12). [`data/provenance.csv`](data/provenance.csv) gives the provenance of each
clip, `data_release_*.json` the SHA-256 of each clip, and `dataset_index_*.csv` the index read by the code.

## Results (validation, 430 clips, threshold 0.5)

| Teacher | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.9395 | 0.9451 | 0.9395 | 0.9393 |

The teacher reaches a pooled val AUC of 0.9915 with the checkpoint from epoch 17 and passed its post-training check
for under-training and BatchNorm stability. The run stored `plots/mn10_teacher_eval_*.json`,
`plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png` and `plots/teacher_data_release_*.json`, and the
training logs are in `logFiles/`.

## Running

The [top-level README](../README.md#training-a-teacher) describes the weights, the links and the training commands.
`notebooks/train_teacher.ipynb` is the Colab runbook of this teacher, and `notebooks/train_teacher_en.ipynb` is its
English version.
