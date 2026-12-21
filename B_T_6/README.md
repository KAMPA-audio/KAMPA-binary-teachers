# B_T_6: water_toilet teacher

Binary teacher that decides whether a 3 s, 16 kHz mono clip is `water_toilet` or `others`.
Part of the [KAMPA binary teachers](../README.md); KAMPA uses the mn10 version of this teacher.

## Data

| Split | water_toilet | others |
|---|---|---|
| train | 1,000 (526 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

Source collections: `aihub` 1,937, `fsd50k` 624, `esc50` 125, `snu_b36_50e` 66, `sins` 36, `voices` 22, `chime_home` 14, `bbc` 12, `bedavin` 12, `clotho` 12. Clip-level provenance is in [`data/provenance.csv`](data/provenance.csv), the SHA-256 of every clip in `data_release_*.json`, and the index read by the code in `dataset_index_*.csv`.

## Results (validation, 430 clips, threshold 0.5)

| Version | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.9837 | 0.9840 | 0.9837 | 0.9837 |
| Segment teacher (B0) | 0.9651 | 0.9654 | 0.9651 | 0.9651 |

mn10 teacher: pooled val AUC 0.9996, checkpoint from epoch 11, gate verdict pass.
Stored outputs: `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`, and the training logs in `logFiles/`.

## Running

Weights, links and training commands: see the [top-level README](../README.md#training-a-teacher).
`notebooks/train_teacher.ipynb` is the Colab runbook that trained both versions (Korean comments).
