# B_T_7: water_shower teacher

Binary teacher that decides whether a 3 s, 16 kHz mono clip is `water_shower` or `others`.
Part of the [KAMPA binary teachers](../README.md); KAMPA uses the mn10 version of this teacher.

## Data

| Split | water_shower | others |
|---|---|---|
| train | 1,000 (501 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

Source collections: `aihub` 1,977, `fsd50k` 575, `esc50` 125, `snu_b36_50e` 40, `sins` 39, `clotho` 38, `voices` 26, `chime_home` 15, `bedavin` 13, `bbc` 12. Clip-level provenance is in [`data/provenance.csv`](data/provenance.csv), the SHA-256 of every clip in `data_release_*.json`, and the index read by the code in `dataset_index_*.csv`.

## Results (validation, 430 clips, threshold 0.5)

| Version | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.9907 | 0.9907 | 0.9907 | 0.9907 |
| Segment teacher (B0) | 0.9651 | 0.9663 | 0.9651 | 0.9651 |

mn10 teacher: pooled val AUC 0.9992, checkpoint from epoch 17, gate verdict pass.
Stored outputs: `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`, and the training logs in `logFiles/`.

## Running

Weights, links and training commands: see the [top-level README](../README.md#training-a-teacher).
`notebooks/train_teacher.ipynb` is the Colab runbook that trained both versions (Korean comments).
