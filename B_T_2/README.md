# B_T_2: dragging teacher

Binary teacher that decides whether a 3 s, 16 kHz mono clip is `dragging` or `others`.
Part of the [KAMPA binary teachers](../README.md); KAMPA uses the mn10 version of this teacher.

## Data

| Split | dragging | others |
|---|---|---|
| train | 1,000 (500 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

Source collections: `aihub` 1,973, `fsd50k` 436, `snu_b36_50e` 218, `esc50` 125, `sins` 36, `voices` 22, `chime_home` 14, `bedavin` 12, `bbc` 12, `clotho` 12. Clip-level provenance is in [`data/provenance.csv`](data/provenance.csv), the SHA-256 of every clip in `data_release_*.json`, and the index read by the code in `dataset_index_*.csv`.

## Results (validation, 430 clips, threshold 0.5)

| Version | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.9395 | 0.9451 | 0.9395 | 0.9393 |
| Segment teacher (B0) | 0.9093 | 0.9097 | 0.9093 | 0.9093 |

mn10 teacher: pooled val AUC 0.9915, checkpoint from epoch 17, gate verdict pass.
Stored outputs: `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`, and the training logs in `logFiles/`.

## Running

Weights, links and training commands: see the [top-level README](../README.md#training-a-teacher).
`notebooks/train_teacher.ipynb` is the Colab runbook that trained both versions (Korean comments).
