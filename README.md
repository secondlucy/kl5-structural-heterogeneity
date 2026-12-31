# Within-grade structural heterogeneity of Kellgren–Lawrence grades 2 and 3 in knee osteoarthritis: a sign-level analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25714087.svg)](https://doi.org/10.5281/zenodo.25714087)

Data and analysis code for the manuscript *"Within-grade structural heterogeneity of Kellgren–Lawrence grades 2 and 3 in knee osteoarthritis: a sign-level analysis"*.

The repository contains **de-identified derived data tables** (no radiographs, names, hospital IDs, or examination dates), the scoring implementation, and a single script that reproduces the headline numbers.

## Contents

| Path | What it is |
|---|---|
| `data/cohort_1850.csv` | 1,850 graded knees: pseudonymised image/patient IDs, original KL grade, patient-level split, age, sex |
| `data/signs_1041.csv` | 1,041 knees with seven-sign vectors, composite score `S`, composite KL grade, structural pathway, primary evidence, four-criterion flag |
| `data/external_1004.csv` | 1,004 knees from the external replication cohort (same fields) |
| `data/oai_470.csv` | 470 valid OAI re-readings with OAI centre KL and the five-sign composite grade (plus seven-sign sensitivity columns) |
| `data/oai_blind_repeats_15.csv` | 15 blind repeat pairs (first vs repeat ratings) |
| `data/test_predictions_41runs.csv` | Per-image predictions on the 304-image test set for 13 backbones × seeds (41 model-seed runs) |
| `data/p0_test_probs_60runs.csv` | Per-image softmax probabilities on the 153-image P0 test set for 4 backbones × 3 losses × 5 seeds (60 runs; same-label retraining) |
| `data/p1_test_probs_85runs.csv` | Per-image softmax probabilities on the 153-image test set for 13 from-scratch backbones × 5 seeds (65) and 4 ImageNet-pretrained backbones × 5 seeds (20): 85 CE runs |
| `src/kl5_score.py` | Reference implementation of the composite score, grade, pathway, primary evidence and same-score statistics |
| `src/reproduce.py` | Recomputes the headline numbers from `data/` and writes `results/reproduced_numbers.json` |
| `results/qwk_v4_5seed.csv` / `.json` | Per-seed and summary QWK for all 41 model-seed runs |
| `results/path_spectrum_1041.csv` | Grade-level pathway spectrum |
| `results/backbone_summary_41runs.csv` | Model-level summary (mean accuracy, QWK, SD, MAE, ±1, KL1 recall) |
| `results/p0_metrics_60runs.csv` | Per-run test metrics (accuracy, macro-F1, QWK, MAE, ±1, per-class recall) for the 60 P0 runs |
| `results/p1_metrics_85runs.csv` | Per-run test metrics for the 85 from-scratch and ImageNet-pretrained runs |
| `docs/DATA_DICTIONARY.md` | Column definitions and coding rules |
| `docs/REPRODUCIBILITY.md` | How each headline number is obtained |
| `src/kl5_audit.py` | One-command label audit: five signs -> grade, pathway, same-score distance, filled reporting checklist |
| `demo/synthetic_signs.csv` | Synthetic 400-knee five-sign table (fixed seed) for running the audit without restricted data |
| `docs/REPORTING_CHECKLIST.md` | Reporting checklist (12 items) that the audit fills |

## Quick start

```bash
python -m pip install -r requirements.txt
python src/reproduce.py
```

Expected key output:

```text
main n=1041  KL={0: 51, 1: 113, 2: 481, 3: 291, 4: 105}
KL2 paths=33  dominant=1-1-1-1  pmax=11.4%  Hnorm=0.889
KL2 |dS|<=0.02: pairs=26812  L1=1.760  primary_diff=64.3%
  exact: n=15016  L1=0.97  diff=50.0% | near: n=11796  L1=2.76  diff=82.3%
external n=1004  KL2 paths=32  same-score diff=59.4%  KL4 four=48.0%
OAI n=470  unweighted QWK=0.724  weighted QWK=0.523  KL4 four=11.0%
```

## Label audit in one command

```bash
python src/kl5_audit.py --demo --out reports/demo          # synthetic data, no restricted data needed
python src/kl5_audit.py --input data/signs_1041.csv --out reports/main
python src/kl5_audit.py --selftest
```

The audit recomputes `S`, the composite KL grade, the pathway and the primary evidence from
`JSN, OST, SCL, DEF, EIC`, checks them against the stored columns, and writes
`audit_report.md` (grade distribution, per-grade pathway spectrum, same-score structural
distance, filled reporting checklist), `audit_report.json`, `path_spectrum.csv` and
`same_score_pairs.csv`. The checklist itself is `docs/REPORTING_CHECKLIST.md`.

## Same-label retraining (P0) predictions

`data/p0_test_probs_60runs.csv` holds the 60 model-seed runs (NextViT, RepLKNet, HireMLP and VMamba x CE, CB-CE and Focal x seeds 0, 33, 50, 100, 1024) trained on the 1,041 composite-KL labels with a patient-level 720/168/153 split. Columns: `model`, `loss`, `seed`, `image_id` (K-code, joins `signs_1041.csv`), `y_true`, `p0`-`p4`, `pred`. `results/p0_metrics_60runs.csv` gives the per-run test metrics; QWK and accuracy recomputed from `pred` match the stored metrics exactly.

## From-scratch and ImageNet-pretrained backbones (85 runs)

`data/p1_test_probs_85runs.csv` holds the 85 CE model-seed runs on the same 153-image test set (720/168/153 patient-level split of the 1,041 composite-KL knees): 13 from-scratch backbones x 5 seeds = 65 runs (`group = scratch`: NextViT, RepLKNet, HireMLP, VMamba, VAN, RepVGG, ResNet50, RepGhostNet, InceptionNeXt, Swin-T, RegNet, MLP-Mixer, ViT) and 4 ImageNet-pretrained backbones x 5 seeds = 20 runs (`group = pretrain`: ResNet50, ConvNeXt-Tiny, EfficientNet-B0, Swin-T). Columns: `group`, `model`, `seed`, `image_id` (K-code, joins `signs_1041.csv`), `y_true`, `p0`-`p4`, `pred`. `results/p1_metrics_85runs.csv` gives per-run accuracy, macro-F1, QWK, MAE, +/-1, per-class recall, best epoch, training minutes and parameter count (runs reused from the P0 60-run set have empty `params_M`). QWK and accuracy recomputed from `pred` match the stored metrics exactly.

## Data availability and privacy

- **Raw radiographs are not included.** They are held by the participating hospitals and cannot be released because of patient privacy and institutional data-use agreements. Access requires ethics approval and a signed data-use agreement; requests should go to the corresponding author.
- **The derived tables are de-identified.** Direct identifiers (names, hospital numbers, dates, original file names) were removed; image and patient identifiers are arbitrary sequential codes. The mapping key is kept separately by the study team and is not part of this repository.
- **OAI-Stanford kneeKL299** is a public research dataset derived from the Osteoarthritis Initiative (OAI). OAI data are available through the NDA portal (https://nda.nih.gov/oai/) after registration and a data-use agreement.

Before making this repository public, confirm that the institutional data-use agreement permits release of the de-identified derived tables. If it does not, keep the repository private and use the "available from the corresponding author upon reasonable request" route.

## Code and license

- Code: MIT License (`LICENSE`).
- Derived data tables: CC BY 4.0 (`DATA_LICENSE.md`), subject to the institutional confirmation above.

## Status

Version 1.4.0, 2026-12-31: updated figure H5 (unique color per backbone, uniform per-model information, group legend removed; figure captions explain same-name backbones). Version 1.3.0, 2026-12-31: added the six manuscript figures (`figures/`, H1-H6; 600 dpi PNG plus editable SVG). Version 1.2.0, 2026-12-29: added the 85-run from-scratch and ImageNet-pretrained test probabilities and metrics (`data/p1_test_probs_85runs.csv`, `results/p1_metrics_85runs.csv`). Archived on Zenodo: concept DOI 10.5281/zenodo.25714087 (v1.1.2 10.5281/zenodo.25714088; v1.2.0 10.5281/zenodo.25747487; v1.3.0 10.5281/zenodo.25835995; v1.4.0 10.5281/zenodo.25836904). The final author list will be added in a later release.
