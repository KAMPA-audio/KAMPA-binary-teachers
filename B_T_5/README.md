# B_T_5: speech teacher

Binary teacher that decides whether a 3 s, 16 kHz mono clip is `speech` (named `talking` in file names and index files) or `others`.
Part of the [KAMPA binary teachers](../README.md); KAMPA uses the mn10 version of this teacher.

## Data

| Split | speech | others |
|---|---|---|
| train | 1,000 (500 augmented) | 1,000 (500 augmented) |
| val | 215 | 215 |
| test | 215 | 215 |

Source collections: `sins_eval` 920, `aihub` 643, `chime6` 330, `fsd50k` 322, `sins` 243, `chime_home` 219, `esc50` 117, `snu_b36_50e` 28, `clotho` 14, `bedavin` 12, `bbc` 12. Clip-level provenance is in [`data/provenance.csv`](data/provenance.csv), the SHA-256 of every clip in `data_release_*.json`, and the index read by the code in `dataset_index_*.csv`.

## Results (validation, 430 clips, threshold 0.5)

| Version | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 teacher | 0.8744 | 0.8958 | 0.8744 | 0.8727 |
| Segment teacher (B0) | 0.8791 | 0.8900 | 0.8791 | 0.8782 |

mn10 teacher: pooled val AUC 0.9926, checkpoint from epoch 11, gate verdict pass.
Stored outputs: `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`, and the training logs in `logFiles/`.

## Running

Weights, links and training commands: see the [top-level README](../README.md#training-a-teacher).
`notebooks/train_teacher.ipynb` is the Colab runbook that trained both versions (Korean comments).
