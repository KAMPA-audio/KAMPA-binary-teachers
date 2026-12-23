# 데이터

[English](README.md) | 한국어

저장소에는 오디오가 없다. 녹음은 아래 제3자 모음에서 왔으며, 원래 제공처에서 받은 뒤 이 문서 끝에 적은 도구로 클립을 다시
만든다.

## 출처 모음

아래 표는 교사마다의 클립 수다. 학습, 검증, 시험을 합쳤고, 증강한 클립은 그 바탕이 된 클립의 모음으로 셌다.

| 출처(`source` 열) | B_T_1 | B_T_2 | B_T_3 | B_T_4 | B_T_5 | B_T_6 | B_T_7 | B_T_8 | 원래 저장소 | 라이선스와 이용 조건 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| AI Hub 생활환경 소음, 데이터셋 71296(`aihub`) | 2,141 | 1,973 | 2,157 | 2,115 | 643 | 1,937 | 1,977 | 1,597 | <https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71296> | 제공처의 이용 정책과 승인(<https://aihub.or.kr/intrcn/guid/usagepolicy.do>), AI Hub에 이용 신청 |
| FSD50K(`fsd50k`) | 431 | 436 | 434 | 446 | 322 | 624 | 575 | 959 | <https://zenodo.org/records/4060432> | 클립마다 CC0, CC BY, CC BY-NC, Sampling+(FSD50K 메타데이터, 기록된 경우 `license` 열) |
| SINS / DCASE 2018 Task 5, 개발 세트(`sins`) | 37 | 36 | 37 | 37 | 243 | 36 | 39 | 44 | <https://zenodo.org/records/1247090> | CC BY-NC 4.0 |
| SINS / DCASE 2018 Task 5, 평가 세트(`sins_eval`) | 0 | 0 | 0 | 0 | 920 | 0 | 0 | 0 | <https://zenodo.org/records/1964758> | CC BY-NC-ND 4.0 |
| CHiME-Home(`chime_home`) | 15 | 14 | 15 | 15 | 219 | 14 | 15 | 24 | <https://archive.org/details/chime-home> | CC BY-NC-SA 3.0 |
| CHiME-6(`chime6`) | 0 | 0 | 0 | 0 | 330 | 0 | 0 | 0 | <https://www.openslr.org/150/> | CC BY-SA 4.0 |
| ESC-50(`esc50`) | 126 | 125 | 125 | 125 | 117 | 125 | 125 | 125 | <https://github.com/karolpiczak/ESC-50> | 모음 전체는 CC BY-NC 3.0, 파일별 Freesound 저작자 표시는 LICENSE에 있다 |
| Clotho 2.1(`clotho`) | 8 | 12 | 10 | 14 | 14 | 12 | 38 | 10 | <https://zenodo.org/records/4783391> | 클립마다 Clotho 메타데이터의 Freesound 라이선스 |
| BeDAViN(`bedavin`) | 12 | 12 | 12 | 12 | 12 | 12 | 13 | 12 | <https://zenodo.org/records/14486235> | CC BY 4.0 |
| BBC Sound Effects, RemArc(`bbc`) | 10 | 12 | 10 | 12 | 12 | 12 | 12 | 12 | <https://sound-effects.bbcrewind.co.uk/> | RemArc 라이선스(개인, 교육, 연구 용도) |
| SNU-B36-50E(`snu_b36_50e`) | 57 | 218 | 36 | 62 | 28 | 66 | 40 | 35 | <https://zenodo.org/records/3257142> | GPL-3.0 |
| VOiCES(`voices`) | 23 | 22 | 24 | 22 | 0 | 22 | 26 | 42 | <https://iqtlabs.github.io/voices/> | CC BY 4.0 |
| 합계 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | | |

AI Hub 이용 정책에 따라, AI Hub 데이터를 쓸 때는 한국지능정보사회진흥원(NIA) 사업의 결과임을 밝힌다.

## `B_T_<n>/data/provenance.csv`

이 파일은 교사의 클립마다 한 행이며 모두 2,860행이다.

| 열 | 내용 |
|---|---|
| `teacher`, `target_class` | 교사 이름과 대상 소리 |
| `filename`, `split`, `label` | 클립 파일 이름, `train`, `val`, `test` 가운데 하나, 대상 클래스 또는 `others` |
| `source` | 출처 모음(위 표) |
| `source_type` | `original`(녹음에서 자름) 또는 `augmented`(같은 교사의 학습 클립으로 만듦) |
| `recording` | 원래 모음의 원본 파일. AI Hub 파일 이름, FSD50K 클립 ID, ESC-50, SINS, CHiME, BBC, BeDAViN, SNU, VOiCES, Clotho의 파일 이름이다. 증강 클립은 바탕이 된 클립의 녹음을 그대로 적는다 |
| `source_subset` | 녹음이 속한 모음의 부분. AI Hub `TS`, `VS` 볼륨, FSD50K `dev`, `eval`, ESC-50 fold, SINS 노드나 세션, CHiME 세션, SNU 폴더, VOiCES 방과 마이크다. 그런 부분이 없는 모음은 비어 있다 |
| `uploader` | 모음의 메타데이터에서 고른 FSD50K와 Clotho 클립의 Freesound 업로더 |
| `source_category` | 모음 안에서 녹음의 범주(한국어로 된 AI Hub 범주 경로, SINS 활동, ESC-50 클래스 등) |
| `original_labels` | 모음이 녹음에 준 라벨 |
| `segment_start_sec`, `segment_end_sec` | 원래 녹음에서 3초를 자른 위치(원본 클립만, FSD50K 클립 107개는 비어 있다) |
| `augmentation`, `augmented_from`, `augmentation_active_ratio` | 밀도 증강(`densify` 또는 `sparsify`), 바탕이 된 학습 클립, 증강 뒤 신호가 있는 구간의 비율 |
| `license`, `url` | 클립을 고를 때 함께 기록한 클립별 라이선스와 페이지 |
| `duration_sec`부터 `channels`까지 | 다시 만든 클립의 신호 통계. 길이, 신호가 있는 초, 채움, RMS, 피크, 클리핑, 조용한 구간, DC 오프셋, 표본화율, 채널 수 |
| `subtype` | WAV 표본 형식, `PCM_16` 또는 `FLOAT`(32비트 부동소수점) |
| `size_bytes`, `sha256` | 다시 만든 클립의 크기와 SHA-256 |

## 오디오 다시 만들기

1. 위에 적은 출처 모음을 받는다.
2. 교사 데이터는 KAMPA `preprocessing/` 폴더의 도구와 KAMPA
   [`reproducibility/`](https://github.com/KAMPA-audio/KAMPA/tree/main/reproducibility) 폴더의 외부 데이터 도구, 후보 목록,
   관문 보고서로 만들었다(`gate_external_candidates.py`, `resplit_teacher_positives.py`, `replace_house_background.py`,
   `reallocate_hard_negatives.py`, `rebuild_talking_m45.py`, `remove_child_speech.py`, `run_augment_all.sh`,
   `make_data_release.py`). 교사마다 클립을 자르고, 증강하고, 목록을 만드는 도구는 `B_T_<n>/preprocessing/`에 있다. 이
   스크립트는 우리 로컬 폴더 구성에 맞춰 썼으므로, 실행하기 전에 스크립트 맨 위의 원본 경로를 확인한다. 몇몇 스크립트는 출처
   엑셀도 읽고 고친다(`--provenance_path`, 기본값 `../data_provenance.xlsx`, `openpyxl` 필요). 이 엑셀은
   [KAMPA](https://github.com/KAMPA-audio/KAMPA/tree/main/data)의 `data/data_provenance.xlsx`이며 그 `data/README.md`에 설명이
   있고, `B_T_<n>/data/provenance.csv`는 이 엑셀의 현재 행을 교사별로 내보낸 것이다.
3. 클립을 `B_T_<n>/data/train/`, `B_T_<n>/data/val/`, `B_T_<n>/data/test/`에 두고, 클립마다
   `B_T_<n>/data/provenance.csv`의 `sha256`(또는 `B_T_<n>/data_release_*.json`)과 대조한다.

스크립트가 신호를 보고 창을 고르거나 무작위로 증강한 클립은, 그 스크립트로 다시 만들어야 바이트까지 같은 클립이 나온다.
