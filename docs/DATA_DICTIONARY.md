# Data dictionary

All tables are UTF-8 CSV with a header row. `image_id` and `patient_id` are arbitrary codes; they carry no clinical meaning.

## `cohort_1850.csv` (1,850 rows)

One row per knee with an original (human-read) KL grade. This is the label table used for deep-learning training, validation and test.

| Column | Type | Meaning |
|---|---|---|
| `image_id` | string | Pseudonymous image code (`K0001` … `K1850`) |
| `patient_id` | string | Pseudonymous patient code (`P0001` …) |
| `kl` | int 0–4 | Original KL grade assigned by the reader |
| `split` | string | Patient-level split: `train` (1,278), `val` (268), `test` (304) |
| `age` | float or blank | Age in years from the DICOM header (available for 1,744 of 1,850) |
| `sex` | `F`/`M` or blank | Sex from the DICOM header |

## `signs_1041.csv` (1,041 rows)

One row per knee with a complete seven-sign vector. `in_1850 = 0` marks one case with seven signs that is not in the 1,850-label table; it is kept because the structural analysis uses all 1,041.

| Column | Type | Meaning |
|---|---|---|
| `image_id` | string | Pseudonymous image code (1,040 share codes with `cohort_1850.csv`; one extra is `K9001`) |
| `patient_id` | string | Pseudonymous patient code |
| `in_1850` | 0/1 | Whether the image is in `cohort_1850.csv` |
| `JSN`, `OST`, `SCL`, `DEF`, `EIC` | int 0–4 | Seven-sign scores: joint-space narrowing, osteophyte, subchondral sclerosis, deformity, intercondylar eminence |
| `LOO`, `ALI` | int 0–4 | Loose body and alignment; recorded but not used in the five-sign composite score |
| `S` | float | Composite score from `src/kl5_score.py` |
| `kl_synthetic` | int 0–4 | Composite KL grade derived from `S` and the low-grade / JSN cap rules |
| `path` | string `a-b-c-d` | Structural pathway: `JSN-OST-SCL-EIC`, each compressed to three levels (0–1→0, 2→1, 3–4→2) |
| `primary` | string | Primary evidence: `JSN`, `OST`, `SCL`, `EIC`, or `none` (raw-scale argmax; ties resolved JSN > OST > SCL > EIC) |
| `four_criteria` | 0/1 | KL 1957 grade-4 criteria: JSN ≥ 3 and OST ≥ 3 and SCL ≥ 3 and DEF ≥ 3 |
| `age`, `sex` | float/string or blank | DICOM demographics where available |
| `split` | string | Patient-level split from `cohort_1850.csv` where available |

## `external_1004.csv` (1,004 rows)

One row per knee in the external replication cohort. Same sign/pathway/primary/four-criterion definitions as `signs_1041.csv`.

| Column | Type | Meaning |
|---|---|---|
| `image_id` | string | Pseudonymous image code (`E0001` …) |
| `patient_id` | string | Pseudonymous patient code (`Q0001` …) |
| `JSN` … `ALI` | int 0–4 | Seven-sign scores |
| `S`, `kl_synthetic`, `path`, `primary`, `four_criteria` | | As in `signs_1041.csv` |
| `side` | `左`/`右` | Laterality |
| `age`, `sex` | float/string | Parsed from the cohort metadata |

## `oai_470.csv` (470 rows)

Valid unique images from the OAI-Stanford `kneeKL299` re-reading (25 uncertain and 5 post-operative images excluded from 500 unique images).

| Column | Type | Meaning |
|---|---|---|
| `image_id` | string | Sequential OAI re-reading code (`OAI_0001` …) |
| `oai_kl` | int 0–4 | OAI centre KL reading (reference label) |
| `JSN` … `ALI` | int 0–4 | Re-read seven-sign scores |
| `S`, `kl_synthetic`, `path`, `primary`, `four_criteria` | | Five-sign composite results (as in the main analysis) |
| `S_7sign`, `kl_7sign` | float / int | Seven-sign sensitivity version (LOO and ALI included) |
| `side` | `R`/`L` | Laterality |

## `oai_blind_repeats_15.csv` (15 rows)

| Column | Meaning |
|---|---|
| `image_id`, `pair_image_id` | Repeat image and its first-pass counterpart |
| `oai_kl` | OAI centre KL of the pair |
| `first_*` | First-pass scores (`JSN` … `ALI`) and `first_kl` |
| `repeat_*` | Repeat scores and `repeat_kl` |

## `test_predictions_41runs.csv` (304 rows × 43 columns)

| Column | Meaning |
|---|---|
| `image_id` | Test-set image code (matches `cohort_1850.csv`) |
| `true_kl` | Original KL label (0–4) |
| `<model>_seed<s>` | Predicted KL (0–4) for that backbone and random seed |

Models and seeds: NextViT, RepLKNet, HireMLP, VAN and VMamba each have seeds 0, 33, 50, 100 and 1024; the other eight backbones (ResNet50, RepVGG, RegNet, RepGhost, InceptionNeXt, Swin, ViT, MLP-Mixer) have seeds 0 and 33. Total 41 columns.

## `p0_test_probs_60runs.csv` (9,180 rows x 11 columns)

Per-image softmax probabilities for the P0 same-label retraining: 4 backbones x 3 losses x 5 seeds = 60 runs, 153 test images each. The test set is a patient-level 720/168/153 split of the 1,041 composite-KL knees (test class counts 7/15/73/44/14 for KL0-KL4).

| Column | Meaning |
|---|---|
| `model` | Backbone: `nextvit`, `replknet`, `hiremlp`, `vmamba` |
| `loss` | Loss: `ce`, `cbce` (class-balanced CE), `focal` |
| `seed` | Random seed: 0, 33, 50, 100, 1024 |
| `image_id` | Test-set K-code, joins `signs_1041.csv` (153 unique) |
| `y_true` | Composite KL label (0-4) |
| `p0`-`p4` | Softmax probability for each grade |
| `pred` | Argmax predicted grade |

## `p0_metrics_60runs.csv` (60 rows x 16 columns)

| Column | Meaning |
|---|---|
| `model`, `loss`, `seed` | Run identifier |
| `accuracy`, `macro_f1`, `qwk`, `mae`, `pm1` | Test metrics |
| `kl0_recall`-`kl4_recall` | Per-class recall |
| `best_epoch`, `minutes`, `tag` | Best epoch (selected on validation accuracy); training minutes; checkpoint rule (`best_by_acc`) |

## `p1_test_probs_85runs.csv` (13,005 rows x 11 columns)

Per-image softmax probabilities for the 85 CE runs: 13 from-scratch backbones x 5 seeds (65) and 4 ImageNet-pretrained backbones x 5 seeds (20), 153 test images each. The test set is the patient-level 720/168/153 split of the 1,041 composite-KL knees (test class counts 7/15/73/44/14 for KL0-KL4).

| Column | Meaning |
|---|---|
| `group` | `scratch` (from-scratch) or `pretrain` (ImageNet-pretrained) |
| `model` | Backbone: nextvit, replknet, hiremlp, vmamba, van, repvgg, resnet50, repghost, inceptionnext, swin, regnet, mlp_mixer, vit (scratch); resnet50, convnext_tiny, efficientnet_b0, swin_t (pretrain) |
| `seed` | Random seed: 0, 33, 50, 100, 1024 |
| `image_id` | Test-set K-code, joins `signs_1041.csv` (153 unique) |
| `y_true` | Composite KL label (0-4) |
| `p0`-`p4` | Softmax probability for each grade |
| `pred` | Argmax predicted grade |

## `p1_metrics_85runs.csv` (85 rows x 17 columns)

| Column | Meaning |
|---|---|
| `group`, `model`, `loss`, `seed` | Run identifier (`loss` is `ce` for all 85 runs) |
| `accuracy`, `macro_f1`, `qwk`, `mae`, `pm1` | Test metrics |
| `kl0_recall`-`kl4_recall` | Per-class recall |
| `best_epoch`, `minutes` | Best epoch (selected on validation accuracy) and training minutes |
| `params_M` | Parameter count in millions (empty for the 20 runs reused from the P0 60-run set) |

## Coding rules

The composite score and grade are implemented in `src/kl5_score.py`. In brief:

- `pri = {JSN, OST}` plus `EIC` when `EIC ≥ 2`.
- `S = max(e_k, k∈pri) + 0.35 × Σ(w_k e_k) / Σ(w_k) + 1.0·I(JSN≥3 and DEF≥3) + 0.4·I(JSN=2 and OST≥2 and SCL≥3)`, where both sums run over signs with `k ≠ k*` and `e_k > 0`; `k*` is the argmax in `pri`.
- Grade thresholds: `S<1→0`, `1≤S<2→1`, `2≤S<3→2`, `3≤S<4→3`, `S≥4→4`, followed by the JSN cap and low-grade rules in `kl5_score.kl()`.
- Weights: JSN 3.0, OST 2.5, SCL 2.0, DEF 2.0, EIC 1.5; LOO and ALI are not used in `S`.
