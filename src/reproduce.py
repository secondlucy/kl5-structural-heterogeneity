# -*- coding: utf-8 -*-
"""Reproduce the headline numbers from the de-identified data tables.

Run from the repository root:
    python src/reproduce.py

Requires: numpy, pandas, scikit-learn, scipy.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import kl5_score as K  # noqa: E402


def entropy_norm(paths):
    c = Counter(paths)
    p = np.array(list(c.values()), float) / len(paths)
    h = -(p * np.log(p)).sum()
    return float(h / np.log(len(c))) if len(c) > 1 else 0.0


def spectrum(df, grade):
    sub = df[df.kl_synthetic == grade]
    c = Counter(sub.path)
    dom, n_dom = c.most_common(1)[0]
    return {
        "n": int(len(sub)),
        "paths": int(len(c)),
        "dominant_path": dom,
        "pmax": float(n_dom / len(sub)),
        "hnorm": entropy_norm(sub.path),
    }


def same_score(df, grade=2, tol=0.02, exclude_same_patient=False):
    sub = df[df.kl_synthetic == grade].reset_index(drop=True)
    S = sub.S.values
    iu = np.triu_indices(len(sub), 1)
    sel = np.abs(S[iu[0]] - S[iu[1]]) <= tol
    a, b = iu[0][sel], iu[1][sel]
    if exclude_same_patient:
        same = sub.patient_id.values[a] == sub.patient_id.values[b]
        a, b = a[~same], b[~same]
    code = np.array([[int(x) for x in p.split("-")] for p in sub.path])
    L = np.abs(code[a] - code[b]).sum(1)
    p_diff = float((sub.primary.values[a] != sub.primary.values[b]).mean())
    return {"pairs": int(a.size), "l1_mean": float(L.mean()), "primary_diff": p_diff}


def weighted_qwk(y, p, prior):
    """y, p: 0-4 arrays; prior: population shares (sum to 1)."""
    y = np.asarray(y, int)
    p = np.asarray(p, int)
    O = np.zeros((5, 5), float)
    for a, b in zip(y, p):
        O[a, b] += 1
    share = O.sum(1) / O.sum()
    W = O * (prior / np.maximum(share, 1e-12))[:, None]
    Ei = np.outer(W.sum(1), W.sum(0)) / W.sum()
    I, J = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    w = (I - J) ** 2 / 16.0
    return float(1 - (w * W).sum() / (w * Ei).sum())


def main():
    out = {}

    # ---------- main cohort: 1,041 seven-sign vectors ----------
    s = pd.read_csv(os.path.join(DATA, "signs_1041.csv"))
    out["main_n"] = int(len(s))
    out["main_kl_dist"] = {int(k): int(v) for k, v in s.kl_synthetic.value_counts().sort_index().items()}
    out["kl2_spectrum"] = spectrum(s, 2)
    out["kl3_spectrum"] = spectrum(s, 3)
    out["kl2_same_score_002"] = same_score(s, 2, 0.02)
    out["kl2_same_score_001"] = same_score(s, 2, 0.01)
    out["kl2_same_score_005"] = same_score(s, 2, 0.05)

    sub = s[s.kl_synthetic == 2]
    # exact vs near, using the same pair definition as the paper
    S = sub.S.values
    iu = np.triu_indices(len(sub), 1)
    d = np.abs(S[iu[0]] - S[iu[1]])
    code = np.array([[int(x) for x in p.split("-")] for p in sub.path])
    L = np.abs(code[iu[0]] - code[iu[1]]).sum(1)
    prim = sub.primary.values
    exact = d < 1e-9
    near = (d > 0) & (d <= 0.02)
    out["kl2_exact"] = {
        "pairs": int(exact.sum()),
        "l1_mean": float(L[exact].mean()),
        "primary_diff": float((prim[iu[0][exact]] != prim[iu[1][exact]]).mean()),
    }
    out["kl2_near"] = {
        "pairs": int(near.sum()),
        "l1_mean": float(L[near].mean()),
        "primary_diff": float((prim[iu[0][near]] != prim[iu[1][near]]).mean()),
    }
    out["kl2_S_unique"] = int(len(np.unique(S)))

    # KL4 four 1957 criteria
    k4 = s[s.kl_synthetic == 4]
    out["kl4_n"] = int(len(k4))
    out["kl4_four"] = float(k4.four_criteria.mean())

    # ---------- external cohort ----------
    e = pd.read_csv(os.path.join(DATA, "external_1004.csv"))
    out["external_n"] = int(len(e))
    out["external_kl_dist"] = {int(k): int(v) for k, v in e.kl_synthetic.value_counts().sort_index().items()}
    out["external_kl2_spectrum"] = spectrum(e, 2)
    out["external_kl2_same_score"] = same_score(e, 2, 0.02, exclude_same_patient=True)
    e4 = e[e.kl_synthetic == 4]
    out["external_kl4_n"] = int(len(e4))
    out["external_kl4_four"] = float(e4.four_criteria.mean())

    # ---------- OAI ----------
    o = pd.read_csv(os.path.join(DATA, "oai_470.csv"))
    out["oai_n"] = int(len(o))
    out["oai_kl_dist"] = {int(k): int(v) for k, v in o.oai_kl.value_counts().sort_index().items()}
    prior = np.array([3253, 1495, 2175, 1086, 251], float)
    prior /= prior.sum()
    y = o.oai_kl.values
    p = o.kl_synthetic.values
    out["oai_unweighted"] = {
        "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
        "exact": float((y == p).mean()),
        "pm1": float((np.abs(y - p) <= 1).mean()),
    }
    out["oai_weighted"] = {
        "qwk": weighted_qwk(y, p, prior),
        "exact": float((y == p).mean()),
        "pm1": float((np.abs(y - p) <= 1).mean()),
    }
    o4 = o[o.oai_kl == 4]
    out["oai_kl4_n"] = int(len(o4))
    out["oai_kl4_four"] = float(o4.four_criteria.mean())
    o2 = o[o.kl_synthetic == 2]
    out["oai_reread_kl2_spectrum"] = {
        "n": int(len(o2)), "paths": int(o2.path.nunique()),
        "pairs": int(K.same_score_stats(o2.S.values, o2.path.values, o2.primary.values, tol=0.02)[0]),
        "l1_mean": float(K.same_score_stats(o2.S.values, o2.path.values, o2.primary.values, tol=0.02)[1]),
        "primary_diff": float(K.same_score_stats(o2.S.values, o2.path.values, o2.primary.values, tol=0.02)[2]),
    }

    # ---------- 41 model-seed runs ----------
    pr = pd.read_csv(os.path.join(DATA, "test_predictions_41runs.csv"))
    true = pr.true_kl.values
    rows, per_seed = [], []
    for col in [c for c in pr.columns if c not in ("image_id", "true_kl")]:
        model, seed = col.rsplit("_seed", 1)
        pred = pr[col].values
        m = {
            "model": model, "seed": seed,
            "acc": float(accuracy_score(true, pred)),
            "QWK": float(cohen_kappa_score(true, pred, weights="quadratic")),
            "MAE": float(np.mean(np.abs(true - pred))),
            "pm1": float(np.mean(np.abs(true - pred) <= 1)),
            "KL1_recall": float((pred[true == 1] == 1).mean()),
            "pred_KL2_share": float((pred == 2).mean()),
        }
        per_seed.append(m)
    pdf = pd.DataFrame(per_seed)
    for model, g in pdf.groupby("model"):
        rows.append({
            "model": model, "n_seed": int(len(g)),
            "acc": float(g.acc.mean()), "QWK": float(g.QWK.mean()),
            "qwk_sd": float(g.QWK.std(ddof=1)) if len(g) > 1 else 0.0,
            "MAE": float(g.MAE.mean()), "pm1": float(g.pm1.mean()),
            "KL1_recall": float(g.KL1_recall.mean()),
            "pred_KL2_share": float(g.pred_KL2_share.mean()),
        })
    summ = pd.DataFrame(rows).sort_values("QWK", ascending=False).reset_index(drop=True)
    out["model_summary"] = summ.round(4).to_dict(orient="records")
    out["model_qwk_range"] = [float(summ.QWK.min()), float(summ.QWK.max())]
    out["n_model_seed_runs"] = int(len(pdf))

    # paired t-tests among the five 5-seed backbones
    top5 = ["nextvit", "replknet", "hiremlp", "van", "vmamba"]
    mat = pdf[pdf.model.isin(top5)].pivot(index="seed", columns="model", values="QWK")
    pairs = []
    for i in range(len(top5)):
        for j in range(i + 1, len(top5)):
            a, b = top5[i], top5[j]
            d = (mat[a] - mat[b]).values
            t, pval = stats.ttest_rel(mat[a].values, mat[b].values)
            pairs.append({"a": a, "b": b, "diff": float(d.mean()), "p": float(pval),
                          "ci_low": float(d.mean() - stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))),
                          "ci_high": float(d.mean() + stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))})
    out["top5_pairs"] = pairs

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "reproduced_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    summ.round(4).to_csv(os.path.join(RES, "backbone_summary_41runs.csv"), index=False, encoding="utf-8")
    pd.DataFrame([spectrum(s, g) for g in range(5)]).to_csv(os.path.join(RES, "path_spectrum_1041.csv"), index=False, encoding="utf-8")

    # ---------- print ----------
    print("=" * 72)
    print("KL5 structural heterogeneity: reproduced headline numbers")
    print("=" * 72)
    print("main n=%d  KL=%s" % (out["main_n"], out["main_kl_dist"]))
    print("KL2 paths=%d  dominant=%s  pmax=%.1f%%  Hnorm=%.3f" % (
        out["kl2_spectrum"]["paths"], out["kl2_spectrum"]["dominant_path"],
        out["kl2_spectrum"]["pmax"] * 100, out["kl2_spectrum"]["hnorm"]))
    ss = out["kl2_same_score_002"]
    print("KL2 |dS|<=0.02: pairs=%d  L1=%.3f  primary_diff=%.1f%%" % (ss["pairs"], ss["l1_mean"], ss["primary_diff"] * 100))
    print("  exact: n=%d  L1=%.2f  diff=%.1f%% | near: n=%d  L1=%.2f  diff=%.1f%%" % (
        out["kl2_exact"]["pairs"], out["kl2_exact"]["l1_mean"], out["kl2_exact"]["primary_diff"] * 100,
        out["kl2_near"]["pairs"], out["kl2_near"]["l1_mean"], out["kl2_near"]["primary_diff"] * 100))
    print("external n=%d  KL2 paths=%d  same-score diff=%.1f%%  KL4 four=%.1f%%" % (
        out["external_n"], out["external_kl2_spectrum"]["paths"],
        out["external_kl2_same_score"]["primary_diff"] * 100, out["external_kl4_four"] * 100))
    print("OAI n=%d  unweighted QWK=%.3f  weighted QWK=%.3f  KL4 four=%.1f%%" % (
        out["oai_n"], out["oai_unweighted"]["qwk"], out["oai_weighted"]["qwk"], out["oai_kl4_four"] * 100))
    print("-" * 72)
    print(summ[["model", "n_seed", "acc", "QWK", "qwk_sd", "pm1", "KL1_recall"]].to_string(index=False))
    print("QWK range: %.4f - %.4f" % tuple(out["model_qwk_range"]))
    print("\nwritten:", os.path.join(RES, "reproduced_numbers.json"))


if __name__ == "__main__":
    main()
