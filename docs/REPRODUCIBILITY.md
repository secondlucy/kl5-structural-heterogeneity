# Reproducibility notes

Run from the repository root:

```bash
python -m pip install -r requirements.txt
python src/reproduce.py
```

The script reads only files under `data/` and writes `results/reproduced_numbers.json`, `results/path_spectrum_1041.csv` and `results/backbone_summary_41runs.csv`.

## Headline numbers and where they come from

| Number | Source | Definition |
|---|---|---|
| 1,041 knees; KL0–4 = 51/113/481/291/105 | `data/signs_1041.csv` | `kl_synthetic` counts |
| KL2: 33 pathways; dominant 1-1-1-1 55/481 = 11.4%; Hnorm 0.889 | `data/signs_1041.csv` | `path` distribution in `kl_synthetic == 2`; Hnorm = H / ln(k), H = Shannon entropy of pathway shares |
| KL2 same-score: 26,812 pairs; L1 1.760; primary evidence differs 64.3% | `data/signs_1041.csv` | All pairs with `|ΔS| ≤ 0.02`; L1 distance between three-level pathway vectors; `primary` inequality |
| Exact: 15,016 pairs; 50.0%; L1 0.97 | `data/signs_1041.csv` | `ΔS < 1e-9` |
| Near: 11,796 pairs; 82.3%; L1 2.76 | `data/signs_1041.csv` | `0 < |ΔS| ≤ 0.02` |
| External KL2: 32 pathways; same-score primary differs 59.4%; KL4 four criteria 48.0% | `data/external_1004.csv` | 59.4% excludes same-patient knee pairs (18,298 pairs); including them gives 59.3% (18,330 pairs) |
| OAI: 470 valid; unweighted QWK 0.724; weighted QWK 0.523; OAI-KL4 four criteria 11.0% | `data/oai_470.csv` | Weighted QWK reweights rows to the OAI grade distribution 3,253/1,495/2,175/1,086/251 |
| QWK range 0.597–0.745; top four range 0.012; largest seed swing 0.064 | `data/test_predictions_41runs.csv` | Quadratic-weighted Cohen's κ on the 304-image test set |

## Notes on definitions

- **Composite grade vs original grade.** `kl_synthetic` is derived from the seven-sign vector by `src/kl5_score.py`. `cohort_1850.csv` contains the original human-read `kl` used as the deep-learning label. They agree for 1,024/1,041 cases with seven signs; the 16 disagreements (plus one missing label) are listed in the manuscript's limitations.
- **Same-score pairs.** Pairs are formed within `kl_synthetic == 2`. `S` is rounded to four decimals in the CSV; the pair selection uses `|ΔS| ≤ 0.02`. Same-patient pairs are excluded only where explicitly stated (external cohort; main-cohort result is unchanged when they are excluded: 26,779 pairs, 64.3%).
- **Primary evidence.** Raw 0–4 scores of JSN, OST, SCL and EIC; argmax with ties resolved JSN > OST > SCL > EIC; all-zero vectors are `none`. This is distinct from the three-level pathway coding.
- **QWK.** `sklearn.metrics.cohen_kappa_score(y_true, y_pred, weights="quadratic")`. The test set is the 304 images in `cohort_1850.csv` with `split == "test"`, in the same order as `test_predictions_41runs.csv`.
- **Seeds.** Five backbones (NextViT, RepLKNet, HireMLP, VAN, VMamba) have five seeds (0, 33, 50, 100, 1024); the other eight have two seeds (0, 33). The five 5-seed backbones were selected by 2-seed test QWK, not by validation performance; this is a known selection bias.

## What `reproduce.py` does not recompute

The script covers the main descriptive numbers and the 41-run QWK table. It does not rerun the patient-cluster bootstrap, the 400-draw rarefaction null distribution, or the paired t-tests/Bonferroni comparisons; those are reported in the manuscript and can be recomputed from the same CSV files with standard libraries. The `results/qwk_v4_5seed.json` file contains the original per-seed QWK values.

## Label audit CLI

`src/kl5_audit.py` recomputes `S`, the composite grade, pathway and primary evidence from the
five ordinal signs, checks them against the stored columns, and writes the label-audit report
(`audit_report.md`, `audit_report.json`, `path_spectrum.csv`, `same_score_pairs.csv`) plus a
filled copy of the reporting checklist (`docs/REPORTING_CHECKLIST.md`).

```bash
python src/kl5_audit.py --input data/signs_1041.csv --out reports/main
python src/kl5_audit.py --demo --out reports/demo
python src/kl5_audit.py --selftest
```

## P0 same-label retraining (60 runs)

`data/p0_test_probs_60runs.csv` stores per-image probabilities for 4 backbones x 3 losses x 5 seeds = 60 runs on the 153-image P0 test set; `results/p0_metrics_60runs.csv` stores the per-run metrics reported in the manuscript. Recomputing QWK and accuracy from `pred` reproduces `results/p0_metrics_60runs.csv` exactly (max abs difference < 1e-6).

## P1 from-scratch and ImageNet-pretrained backbones (85 runs)

`data/p1_test_probs_85runs.csv` stores per-image probabilities for 13 from-scratch backbones x 5 seeds (65 runs) and 4 ImageNet-pretrained backbones x 5 seeds (20 runs) on the 153-image test set; `results/p1_metrics_85runs.csv` stores the per-run metrics. Recomputing QWK and accuracy from `pred` reproduces `results/p1_metrics_85runs.csv` exactly (max abs difference < 1e-6); all 153 `image_id` values are present in `signs_1041.csv` and `y_true` matches `kl_synthetic`.
