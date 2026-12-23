# Data

English | [한국어](README.ko.md)

The repository contains no audio. The recordings come from the third-party collections below, which have to be
obtained from the original providers, and the tools listed at the end of this page rebuild the clips.

## Source collections

The table gives the number of clips per teacher, with train, validation and test together and augmented copies
counted under the collection of the clip they were made from.

| Source (`source` column) | B_T_1 | B_T_2 | B_T_3 | B_T_4 | B_T_5 | B_T_6 | B_T_7 | B_T_8 | Original repository | License / terms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| AI Hub living-environment noise, dataset 71296 (`aihub`) | 2,141 | 1,973 | 2,157 | 2,115 | 643 | 1,937 | 1,977 | 1,597 | <https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71296> | Provider usage policy and approval (<https://aihub.or.kr/intrcn/guid/usagepolicy.do>); request access from AI Hub |
| FSD50K (`fsd50k`) | 431 | 436 | 434 | 446 | 322 | 624 | 575 | 959 | <https://zenodo.org/records/4060432> | Per clip: CC0, CC BY, CC BY-NC or Sampling+ (FSD50K metadata; `license` column where recorded) |
| SINS / DCASE 2018 Task 5, development set (`sins`) | 37 | 36 | 37 | 37 | 243 | 36 | 39 | 44 | <https://zenodo.org/records/1247090> | CC BY-NC 4.0 |
| SINS / DCASE 2018 Task 5, evaluation set (`sins_eval`) | 0 | 0 | 0 | 0 | 920 | 0 | 0 | 0 | <https://zenodo.org/records/1964758> | CC BY-NC-ND 4.0 |
| CHiME-Home (`chime_home`) | 15 | 14 | 15 | 15 | 219 | 14 | 15 | 24 | <https://archive.org/details/chime-home> | CC BY-NC-SA 3.0 |
| CHiME-6 (`chime6`) | 0 | 0 | 0 | 0 | 330 | 0 | 0 | 0 | <https://www.openslr.org/150/> | CC BY-SA 4.0 |
| ESC-50 (`esc50`) | 126 | 125 | 125 | 125 | 117 | 125 | 125 | 125 | <https://github.com/karolpiczak/ESC-50> | CC BY-NC 3.0 for the collection; keep the per-file Freesound attribution in its LICENSE |
| Clotho 2.1 (`clotho`) | 8 | 12 | 10 | 14 | 14 | 12 | 38 | 10 | <https://zenodo.org/records/4783391> | Per clip, Freesound license in the Clotho metadata |
| BeDAViN (`bedavin`) | 12 | 12 | 12 | 12 | 12 | 12 | 13 | 12 | <https://zenodo.org/records/14486235> | CC BY 4.0 |
| BBC Sound Effects, RemArc (`bbc`) | 10 | 12 | 10 | 12 | 12 | 12 | 12 | 12 | <https://sound-effects.bbcrewind.co.uk/> | RemArc licence (personal, educational and research use) |
| SNU-B36-50E (`snu_b36_50e`) | 57 | 218 | 36 | 62 | 28 | 66 | 40 | 35 | <https://zenodo.org/records/3257142> | GPL-3.0 |
| VOiCES (`voices`) | 23 | 22 | 24 | 22 | 0 | 22 | 26 | 42 | <https://iqtlabs.github.io/voices/> | CC BY 4.0 |
| Total | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | 2,860 | | |

Uses of the AI Hub data must state that it is a result of the project of the National Information Society Agency
(NIA), as the AI Hub usage policy requires.

## `B_T_<n>/data/provenance.csv`

The file has one row per clip of the teacher, 2,860 rows in total.

| Column | Content |
|---|---|
| `teacher`, `target_class` | Teacher name and its target sound |
| `filename`, `split`, `label` | Clip file name, `train`/`val`/`test`, and the target class or `others` |
| `source` | Source collection (table above) |
| `source_type` | `original` (cut from a recording) or `augmented` (made from a training clip of the same teacher) |
| `recording` | Original file in the source collection: AI Hub file name, FSD50K clip ID, ESC-50 / SINS / CHiME / BBC / BeDAViN / SNU / VOiCES / Clotho file name. Augmented clips repeat the recording of the clip they were made from. |
| `source_subset` | Part of the collection the recording belongs to: AI Hub `TS`/`VS` volume, FSD50K `dev`/`eval`, ESC-50 fold, SINS node or session, CHiME session, SNU folder, VOiCES room and microphone. Empty where the collection has no such part. |
| `uploader` | Freesound uploader of FSD50K and Clotho clips picked from the collections' metadata |
| `source_category` | Category of the recording in its collection (AI Hub category path in Korean, SINS activity, ESC-50 class, ...) |
| `original_labels` | Labels the collection gives the recording |
| `segment_start_sec`, `segment_end_sec` | Position of the 3 s cut in the original recording (original clips only, empty for 107 FSD50K clips) |
| `augmentation`, `augmented_from`, `augmentation_active_ratio` | Density augmentation (`densify` or `sparsify`), the training clip it was made from, and the share of active signal after augmentation |
| `license`, `url` | Per-clip license and page, where the clip was picked with them |
| `duration_sec` ... `channels` | Signal statistics of the rebuilt clip: duration, active seconds, padding, RMS, peak, clipping, silence, DC offset, sample rate, channels |
| `subtype` | WAV sample format, `PCM_16` or `FLOAT` (32-bit float) |
| `size_bytes`, `sha256` | Size and SHA-256 of the rebuilt clip |

## Rebuilding the audio

1. Obtain the source collections listed above.
2. The teacher data were built with the tools in KAMPA's `preprocessing/` folder and the external-data tools,
   candidate lists and gate reports in KAMPA's [`reproducibility/`](https://github.com/KAMPA-audio/KAMPA/tree/main/reproducibility)
   folder (`gate_external_candidates.py`, `resplit_teacher_positives.py`, `replace_house_background.py`,
   `reallocate_hard_negatives.py`, `rebuild_talking_m45.py`, `remove_child_speech.py`, `run_augment_all.sh`,
   `make_data_release.py`). The per-teacher tools that cut, augment and index clips are in `B_T_<n>/preprocessing/`.
   These scripts were written for our local folder layout, so check the source paths at the top of each script
   before running it. Several of them also read and update a provenance workbook (`--provenance_path`, default
   `../data_provenance.xlsx`, which needs `openpyxl`). The workbook is `data/data_provenance.xlsx` of
   [KAMPA](https://github.com/KAMPA-audio/KAMPA/tree/main/data), described in its `data/README.md`, and
   `B_T_<n>/data/provenance.csv` is the per-teacher export of its current rows.
3. Place the clips in `B_T_<n>/data/train/`, `B_T_<n>/data/val/` and `B_T_<n>/data/test/` and check each one against
   `sha256` in `B_T_<n>/data/provenance.csv` (or `B_T_<n>/data_release_*.json`).

Where a script picks the window from the signal or augments a clip with random choices, rebuild the clip with that
script to obtain identical bytes.
