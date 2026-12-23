# KAMPA binary teachers

[English](README.md) | 한국어

[KAMPA](https://github.com/KAMPA-audio/KAMPA)가 쓰는 이진 교사 모델 8개의 학습 코드, 데이터 목록, 클립 출처,
저장된 결과입니다. 교사 모델은 3초 길이의 16 kHz 모노 클립이 지정된 소리 하나에 속하는지, 아니면 `others`인지를
판단합니다. KAMPA는 교사 8개를 고정해 두고 그 점수를 합쳐 9클래스 학생 모델의 가짜 정답(pseudo-label)을 만듭니다.

Su Jin Ahn, Haeng Woon Kim, Ji Su Park (원고 준비 중)

## 교사 모델

| 교사 | 대상 소리 | 학습(대상 / others) | 검증(대상 / others) | 시험(대상 / others) |
|---|---|---|---|---|
| [B_T_1](B_T_1/) | `heavy_impact` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_2](B_T_2/) | `dragging` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_3](B_T_3/) | `construction` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_4](B_T_4/) | `machine_noise` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_5](B_T_5/) | `speech`(어른 말소리와 TV) | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_6](B_T_6/) | `water_toilet` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_7](B_T_7/) | `water_shower` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |
| [B_T_8](B_T_8/) | `dog_bark` | 1,000 / 1,000 | 215 / 215 | 215 / 215 |

파일 이름과 목록 파일에는 `speech` 클래스가 `talking`으로 적혀 있습니다.

교사는 AudioSet으로 사전학습한 EfficientAT mn10에 이진 분류 헤드를 붙인 모델이며 3초 클립 전체를 봅니다. 학습 코드는
`teacher_mn10/`에 있습니다.

## 결과

교사마다 검증 데이터(430개 클립)에서 판정 기준 0.5로 잰 값입니다. Precision, Recall, F1은 두 클래스의 매크로
평균입니다. "Pooled val AUC"는 그 교사의 검증 데이터에 나머지 교사 7개의 검증 대상 클립 1,505개를 모두 `others`로
더해서 잽니다.

| 교사 | 대상 | Accuracy | Macro Precision | Macro Recall | Macro F1 | Pooled val AUC |
|---|---|---|---|---|---|---|
| B_T_1 | heavy_impact | 0.9721 | 0.9725 | 0.9721 | 0.9721 | 0.9989 |
| B_T_2 | dragging | 0.9395 | 0.9451 | 0.9395 | 0.9393 | 0.9915 |
| B_T_3 | construction | 0.9698 | 0.9699 | 0.9698 | 0.9698 | 0.9985 |
| B_T_4 | machine_noise | 0.9442 | 0.9461 | 0.9442 | 0.9441 | 0.9871 |
| B_T_5 | speech | 0.8744 | 0.8958 | 0.8744 | 0.8727 | 0.9926 |
| B_T_6 | water_toilet | 0.9837 | 0.9840 | 0.9837 | 0.9837 | 0.9996 |
| B_T_7 | water_shower | 0.9907 | 0.9907 | 0.9907 | 0.9907 | 0.9992 |
| B_T_8 | dog_bark | 0.9698 | 0.9698 | 0.9698 | 0.9698 | 0.9945 |

각 값은 실행이 쓴 `B_T_<n>/plots/mn10_teacher_eval_*.json`에서 가져왔습니다.
[`results/teacher_summary.csv`](results/teacher_summary.csv)에는 여기에 더해 클립 수, 저장한 에폭, 각 교사가 다른
교사의 검증 대상을 자기 소리로 판정한 평균 비율, 실행마다 쓴 목록 파일의 SHA-256이 있습니다.

### 학습 설정

Adam(학습률 1e-4, weight decay 1e-4), 배치당 클립 16개, ReduceLROnPlateau(factor 0.5, patience 3), 검증 손실이
10에폭 동안 나아지지 않으면 멈추는 조기 종료, 최대 80에폭, SpecAugment, 시드 42를 씁니다. pooled val AUC가 가장
높은 체크포인트를 저장합니다. 학습은 Google Colab의 NVIDIA L4 GPU(Python 3.13, PyTorch 2.11)에서 했습니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `B_T_<n>/teacher_mn10/` | 교사 학습 코드: 데이터 읽기, 모델, 학습 루프, 평가 |
| `B_T_<n>/preprocessing/` | 교사 클립을 자르고, 증강하고, 목록을 만들고, 검사하는 도구 |
| `B_T_<n>/third_party/efficientat/` | EfficientAT mn10 모델 코드(MIT License, 해당 폴더의 LICENSE 참고) |
| `B_T_<n>/notebooks/train_teacher.ipynb` | 교사 학습 Colab 실행 기록(한국어 주석) |
| `B_T_<n>/dataset_index_*.csv` | 코드가 읽는 목록 파일: `path,label` |
| `B_T_<n>/data_release_*.json` | 교사의 모든 오디오 클립의 SHA-256 |
| `B_T_<n>/data/provenance.csv` | 클립마다 한 행: 출처 모음, 원본 녹음, 자른 위치, 증강, 신호 통계, SHA-256 |
| `B_T_<n>/plots/`, `B_T_<n>/logFiles/` | 위 결과를 만든 실행의 저장된 출력 |
| `results/` | 교사 8개의 요약표 |
| `scripts/` | `download_weights.sh`, `link_code_names.sh` |

## 설치

bash, `curl`, `unzip`이 있는 Linux가 필요합니다. 스크립트가 심볼릭 링크를 만들기
때문입니다. Python 3.8을 쓰며 로컬 CPU 실행용으로 판을 고정했습니다(macOS에서는 `requirements.txt`의
`+cpu`를 뺍니다).

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip wheel setuptools
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## 가중치

학습한 교사는 KAMPA와 함께 공개했습니다([Release v1.0.0](https://github.com/KAMPA-audio/KAMPA/releases/tag/v1.0.0)).

```bash
bash scripts/download_weights.sh
```

이 스크립트는 교사마다 파일을 `B_T_<n>/model/`에 놓고 EfficientAT mn10 AudioSet 가중치
(`mn10_as_mAP_471.pt`, EfficientAT release v0.0.1)를 `B_T_<n>/weights/`에 복사한 뒤 모든 파일의 SHA-256을
확인합니다.

## 데이터

이 저장소에는 오디오가 없습니다. [`data/README.md`](data/README.md)에 출처 모음과 이용 조건,
`B_T_<n>/data/provenance.csv`의 열 설명, 클립을 다시 만드는 방법이 있습니다. 다시 만든 클립은
`B_T_<n>/data/train/`, `B_T_<n>/data/val/`, `B_T_<n>/data/test/`에 들어가고 `B_T_<n>/data_release_*.json`과
대조해 확인할 수 있습니다.

## 교사 학습

코드는 pooled val AUC를 계산하려고 다른 교사의 검증 클립을 읽고 다른 교사 폴더를 코드 식별자(아래 표)로 찾습니다.
처음 한 번 링크를 만듭니다.

```bash
bash scripts/link_code_names.sh
```

그다음 교사 폴더에서, 아래 표의 `<id>`를 넣어 실행합니다.

```bash
cd B_T_1
python -m teacher_mn10.train_teacher --mark_version <id> --overfit_check 64   # small-batch overfit check before training
python -m teacher_mn10.train_teacher --mark_version <id>                      # training, then evaluation
```

학습은 저장된 결과와 내려받은 가중치와 같은 파일 이름으로 씁니다. `model/mn10_teacher_<id>.pt`와
`plots/`의 파일을 덮어씁니다. `git checkout -- B_T_<n>/plots`로 저장된 출력을,
`bash scripts/download_weights.sh`로 공개 가중치를 되돌릴 수 있습니다. mn10 교사를 빠르게 돌려 보려면
`--max_clips 32 --epochs 1`을 붙입니다. 이때 파일 이름 끝에 `_smoke`가 붙습니다.

mn10 교사는 NVIDIA Blackwell GPU(compute capability 10.x, 12.x)에서 멈춥니다. 저희 실험에서 이 GPU의 한 집계
연산이 틀린 값을 냈기 때문입니다. 다른 GPU나 `--device cpu`를 씁니다.

`notebooks/train_teacher.ipynb`는 같은 명령을 실험의 Colab 구성에서 실행합니다. 코드 식별자로 이름 붙인 폴더가
`/content/drive/MyDrive/NewProject/codes/experiments/` 아래에 있고 그 옆에 KAMPA가 있다고 가정합니다.

다시 학습한 교사를 KAMPA에서 쓰려면, 링크를 만든 뒤 KAMPA의 `model/import_teachers.py --kind mn10 --source_root
<this repository>`를 실행합니다.

## 코드 식별자

코드, 파일 이름, 저장된 출력은 교사마다 작업용 식별자를 씁니다. 이 식별자를 `--mark_version`으로 넘기며
`dataset_index_<id>.csv`, `mn10_teacher_<id>.pt` 같은 이름과 KAMPA의 교사 목록 파일에 나옵니다.

| 교사 | `<id>` |
|---|---|
| B_T_1 | `mark4.1` |
| B_T_2 | `mark4.2` |
| B_T_3 | `mark4.3` |
| B_T_4 | `mark4.4` |
| B_T_5 | `mark4.5` |
| B_T_6 | `mark4.6` |
| B_T_7 | `mark4.7` |
| B_T_8 | `mark4.8` |

## 라이선스

PolyForm Noncommercial License 1.0.0을 따르며 전문은 [LICENSE](LICENSE)에 있습니다. `B_T_<n>/third_party/efficientat/`의
EfficientAT 코드는 MIT License를 따릅니다. 오디오 모음은 각자의 이용 조건이 있습니다([`data/README.md`](data/README.md) 참고).

## 인용

[CITATION.cff](CITATION.cff)를 참고합니다.
