# KAMPA binary teachers

[English](README.md) | 한국어

이 저장소에는 [KAMPA](https://github.com/KAMPA-audio/KAMPA)가 쓰는 이진 교사 여덟 개의 학습 코드, 데이터 목록, 클립 출처,
저장된 결과가 있다. 교사는 3초 길이의 16 kHz 모노 클립이 지정된 소리 하나에 속하는지, 아니면 `others`인지를 판단한다.
KAMPA는 교사 여덟 개를 고정해 두고 그 점수를 합쳐 아홉 클래스 학생 모델의 가짜 정답을 만든다.

Su Jin Ahn, Haeng Woon Kim, Ji Su Park (원고 준비 중)

## 교사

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

파일 이름과 목록 파일에는 `speech` 클래스가 `talking`으로 적혀 있다.

교사는 AudioSet으로 사전학습한 EfficientAT mn10에 이진 분류 헤드를 붙인 모델이며 3초 클립 전체를 본다. 학습 코드는
`teacher_mn10/`에 있다.

## 결과

아래 표는 교사마다 검증 데이터(430개 클립)에서 판정 기준 0.5로 잰 값이다. Precision, Recall, F1은 두 클래스의 매크로
평균이다. Pooled val AUC는 그 교사의 검증 데이터에 나머지 교사 일곱 개의 검증 대상 클립 1,505개를 `others`로 더해서 잰다.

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

각 값은 실행이 쓴 `B_T_<n>/plots/mn10_teacher_eval_*.json`에서 가져왔다.
[`results/teacher_summary.csv`](results/teacher_summary.csv)에는 여기에 더해 클립 수, 저장한 에폭, 각 교사가 다른 교사의
검증 대상을 자기 소리로 판정한 평균 비율, 실행마다 쓴 목록 파일의 SHA-256이 있다.

### 학습 설정

교사는 Adam(학습률 1e-4, weight decay 1e-4)으로 배치마다 클립 16개씩 학습했고, ReduceLROnPlateau(factor 0.5, patience 3),
SpecAugment, 시드 42를 썼다. 학습은 검증 손실이 10에폭 동안 나아지지 않거나 80에폭에 이르면 멈추고, pooled val AUC가 가장
높은 체크포인트를 저장한다. 학습은 Google Colab의 NVIDIA L4 GPU(Python 3.13, PyTorch 2.11)에서 했다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `B_T_<n>/teacher_mn10/` | 데이터 읽기, 모델, 학습 루프, 평가를 담은 교사 학습 코드 |
| `B_T_<n>/preprocessing/` | 교사 클립을 자르고, 증강하고, 목록을 만들고, 검사하는 도구 |
| `B_T_<n>/third_party/efficientat/` | EfficientAT mn10 모델 코드(MIT License, 해당 폴더의 LICENSE 참고) |
| `B_T_<n>/notebooks/train_teacher.ipynb`, `train_teacher_en.ipynb` | 교사 학습 Colab 실행 기록의 국문판과 영문판 |
| `B_T_<n>/dataset_index_*.csv` | 코드가 읽는 목록 파일이며 열은 `path,label`이다 |
| `B_T_<n>/data_release_*.json` | 교사의 오디오 클립마다의 SHA-256 |
| `B_T_<n>/data/provenance.csv` | 클립마다 한 행이며 출처 모음, 원본 녹음, 자른 위치, 증강, 신호 통계, SHA-256을 적었다 |
| `B_T_<n>/plots/`, `B_T_<n>/logFiles/` | 위 결과를 만든 실행의 저장된 출력 |
| `results/` | 교사 여덟 개의 요약표 |
| `scripts/` | `download_weights.sh`, `link_code_names.sh` |

## 설치

스크립트가 심볼릭 링크를 만들므로 bash, `curl`, `unzip`이 있는 Linux가 필요하다. 코드는 Python 3.8에서 돌고,
`requirements.txt`에 로컬 CPU 실행용 패키지 판을 고정했다. macOS에서는 `requirements.txt`의 `+cpu`를 뺀다.

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip wheel setuptools
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## 가중치

학습한 교사는 KAMPA의 [Release v1.0.0](https://github.com/KAMPA-audio/KAMPA/releases/tag/v1.0.0)에 함께 공개했다.

```bash
bash scripts/download_weights.sh
```

이 스크립트는 교사마다 파일을 `B_T_<n>/model/`에 놓고, EfficientAT mn10 AudioSet 가중치(`mn10_as_mAP_471.pt`,
EfficientAT release v0.0.1)를 `B_T_<n>/weights/`에 복사한 뒤 파일마다 SHA-256을 확인한다.

## 데이터

저장소에는 오디오가 없다. [`data/README.md`](data/README.md)에 출처 모음과 이용 조건, `B_T_<n>/data/provenance.csv`의 열
설명, 클립을 다시 만드는 방법을 적었다. 다시 만든 클립은 `B_T_<n>/data/train/`, `B_T_<n>/data/val/`,
`B_T_<n>/data/test/`에 들어가며, `B_T_<n>/data_release_*.json`과 대조해 확인할 수 있다.

## 교사 학습

코드는 pooled val AUC를 계산하려고 다른 교사의 검증 클립을 읽고, 다른 교사 폴더를 코드 식별자로 찾는다. 처음 학습하기
전에 다음 명령으로 링크를 만든다.

```bash
bash scripts/link_code_names.sh
```

그다음 교사 폴더에서 코드 식별자 절의 표에 있는 `<id>`를 넣어 학습을 실행한다.

```bash
cd B_T_1
python -m teacher_mn10.train_teacher --mark_version <id> --overfit_check 64   # small-batch overfit check before training
python -m teacher_mn10.train_teacher --mark_version <id>                      # training, then evaluation
```

학습은 저장된 결과와 내려받은 가중치의 파일 이름으로 쓰므로 `model/mn10_teacher_<id>.pt`와 `plots/`의 파일을 덮어쓴다.
`git checkout -- B_T_<n>/plots`로 저장된 출력을, `bash scripts/download_weights.sh`로 공개 가중치를 되돌린다. 짧게 돌려
보려면 `--max_clips 32 --epochs 1`을 붙이며, 이때 파일 이름 끝에 `_smoke`가 붙는다.

mn10 교사는 NVIDIA Blackwell GPU(compute capability 10.x, 12.x)에서 멈춘다. 우리 실행에서 이 GPU의 한 집계 연산이 틀린
값을 냈기 때문이다. 이런 GPU에서는 `--device cpu`나 다른 GPU를 쓴다.

`notebooks/train_teacher.ipynb`와 영문판 `notebooks/train_teacher_en.ipynb`는 같은 명령을 실험의 Colab 구성에서 실행한다. 이 구성에서는 코드 식별자로 이름 붙인
폴더가 `/content/drive/MyDrive/NewProject/codes/experiments/` 아래에 KAMPA와 나란히 있다.

다시 학습한 교사를 KAMPA에서 쓰려면 링크를 만든 뒤 KAMPA의
`model/import_teachers.py --kind mn10 --source_root <this repository>`를 실행한다.

## 코드 식별자

코드, 파일 이름, 저장된 출력은 교사마다 작업용 식별자를 쓴다. 이 식별자는 `--mark_version`으로 넘기며,
`dataset_index_<id>.csv`, `mn10_teacher_<id>.pt` 같은 이름과 KAMPA의 교사 목록 파일에 나온다.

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

코드는 PolyForm Noncommercial License 1.0.0으로 공개한다([LICENSE](LICENSE)). `B_T_<n>/third_party/efficientat/`의
EfficientAT 코드는 MIT License를 따르고, 오디오 모음은 각자의 이용 조건을 따른다([`data/README.md`](data/README.md) 참고).

## 인용

인용 정보는 [CITATION.cff](CITATION.cff)에 있다.
