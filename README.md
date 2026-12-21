# Within-grade structural heterogeneity of composite Kellgren–Lawrence grades

Data and analysis code for the manuscript *"Within-grade structural heterogeneity of composite Kellgren–Lawrence grades and its implications for deep learning evaluation"*.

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
| `src/kl5_score.py` | Reference implementation of the composite score, grade, pathway, primary evidence and same-score statistics |
| `src/reproduce.py` | Recomputes the headline numbers from `data/` and writes `results/reproduced_numbers.json` |
| `results/qwk_v4_5seed.csv` / `.json` | Per-seed and summary QWK for all 41 model-seed runs |
| `results/path_spectrum_1041.csv` | Grade-level pathway spectrum |
| `results/backbone_summary_41runs.csv` | Model-level summary (mean accuracy, QWK, SD, MAE, ±1, KL1 recall) |
| `docs/DATA_DICTIONARY.md` | Column definitions and coding rules |
| `docs/REPRODUCIBILITY.md` | How each headline number is obtained |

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

## Data availability and privacy

- **Raw radiographs are not included.** They are held by the participating hospitals and cannot be released because of patient privacy and institutional data-use agreements. Access requires ethics approval and a signed data-use agreement; requests should go to the corresponding author.
- **The derived tables are de-identified.** Direct identifiers (names, hospital numbers, dates, original file names) were removed; image and patient identifiers are arbitrary sequential codes. The mapping key is kept separately by the study team and is not part of this repository.
- **OAI-Stanford kneeKL299** is a public research dataset derived from the Osteoarthritis Initiative (OAI). OAI data are available through the NDA portal (https://nda.nih.gov/oai/) after registration and a data-use agreement.

Before making this repository public, confirm that the institutional data-use agreement permits release of the de-identified derived tables. If it does not, keep the repository private and use the "available from the corresponding author upon reasonable request" route.

## Code and license

- Code: MIT License (`LICENSE`).
- Derived data tables: CC BY 4.0 (`DATA_LICENSE.md`), subject to the institutional confirmation above.

## Status

Version 1.0, 2026-12-21. A Zenodo DOI and the final author list will be added after the first public release.
