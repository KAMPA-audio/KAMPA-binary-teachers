# B_T_4: machine_noise teacher

Binary teacher that decides whether a 3 s, 16 kHz mono clip is `machine_noise` or `others`.
Part of the [KAMPA binary teachers](../README.md); KAMPA uses the mn10 version of this teacher.

## Data

| Split | machine_noise | others |
|---|---|---|
| train | 1,000 (500 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

Source collections: `aihub` 2,115, `fsd50k` 446, `esc50` 125, `snu_b36_50e` 62, `sins` 37, `voices` 22, `chime_home` 15, `clotho` 14, `bedavin` 12, `bbc` 12. Clip-level provenance is in [`data/provenance.csv`](data/provenance.csv), the SHA-256 of every clip in `data_release_*.json`, and the index read by the code in `dataset_index_*.csv`.

## Results (validation, 430 clips, threshold 0.5)

| Version | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.9442 | 0.9461 | 0.9442 | 0.9441 |
| Segment teacher (B0) | 0.8977 | 0.8980 | 0.8977 | 0.8977 |

mn10 teacher: pooled val AUC 0.9871, checkpoint from epoch 19, gate verdict pass.
Stored outputs: `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`, and the training logs in `logFiles/`.

## Running

Weights, links and training commands: see the [top-level README](../README.md#training-a-teacher).
`notebooks/train_teacher.ipynb` is the Colab runbook that trained both versions (Korean comments).
