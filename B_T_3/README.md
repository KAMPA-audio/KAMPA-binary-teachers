# B_T_3: construction teacher

Binary teacher that decides whether a 3 s, 16 kHz mono clip is `construction` or `others`.
Part of the [KAMPA binary teachers](../README.md); KAMPA uses the mn10 version of this teacher.

## Data

| Split | construction | others |
|---|---|---|
| train | 1,000 (500 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

Source collections: `aihub` 2,157, `fsd50k` 434, `esc50` 125, `sins` 37, `snu_b36_50e` 36, `voices` 24, `chime_home` 15, `bedavin` 12, `bbc` 10, `clotho` 10. Clip-level provenance is in [`data/provenance.csv`](data/provenance.csv), the SHA-256 of every clip in `data_release_*.json`, and the index read by the code in `dataset_index_*.csv`.

## Results (validation, 430 clips, threshold 0.5)

| Version | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.9698 | 0.9699 | 0.9698 | 0.9698 |
| Segment teacher (B0) | 0.9558 | 0.9563 | 0.9558 | 0.9558 |

mn10 teacher: pooled val AUC 0.9985, checkpoint from epoch 19, gate verdict pass.
Stored outputs: `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`, and the training logs in `logFiles/`.

## Running

Weights, links and training commands: see the [top-level README](../README.md#training-a-teacher).
`notebooks/train_teacher.ipynb` is the Colab runbook that trained both versions (Korean comments).
