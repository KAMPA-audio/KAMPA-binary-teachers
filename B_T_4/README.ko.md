# B_T_4: machine_noise 교사

[English](README.md) | 한국어

이 이진 교사는 3초 길이의 16 kHz 모노 클립이 `machine_noise`인지 `others`인지 판단한다. [KAMPA 이진 교사](../README.ko.md) 여덟
개 가운데 하나다.

## 데이터

| 분할 | machine_noise | others |
|---|---|---|
| 학습 | 1,000(증강 500) | 1,000(증강 500) |
| 검증 | 215 | 215 |
| 시험 | 215 | 215 |

클립의 출처는 `aihub`(2,115), `fsd50k`(446), `esc50`(125), `snu_b36_50e`(62), `sins`(37), `voices`(22), `chime_home`(15), `clotho`(14), `bedavin`(12), `bbc`(12)이다. [`data/provenance.csv`](data/provenance.csv)에 클립마다의 출처가,
`data_release_*.json`에 클립마다의 SHA-256이, `dataset_index_*.csv`에 코드가 읽는 목록이 있다.

## 결과(검증 데이터 430개 클립, 판정 기준 0.5)

| 교사 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| mn10 교사 | 0.9442 | 0.9461 | 0.9442 | 0.9441 |

이 교사의 pooled val AUC는 0.9871이며 19에폭의 체크포인트를 썼고, 학습 부족과 BatchNorm 안정성을 보는 학습 후 판정을
통과했다. 실행은 `plots/mn10_teacher_eval_*.json`, `plots/mn10_teacher_history_*.csv`, `plots/mn10_teacher_curve_*.png`,
`plots/teacher_data_release_*.json`을 저장했고, 학습 로그는 `logFiles/`에 있다.

## 실행

가중치, 링크, 학습 명령은 [맨 위 README](../README.ko.md#교사-학습)에 있다. `notebooks/train_teacher.ipynb`는 이 교사의
Colab 실행 기록이고, `notebooks/train_teacher_en.ipynb`는 그 영문판이다.
