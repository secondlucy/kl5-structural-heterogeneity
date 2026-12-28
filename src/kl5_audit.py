#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kl5_audit.py — one-command label audit for composite KL grades.

From a table of five ordinal signs (JSN, OST, SCL, DEF, EIC; each 0-4) the tool
recomputes the frozen composite score S, the composite KL grade, the structural
pathway and the primary evidence, then reports the within-grade heterogeneity
metrics used in the manuscript, and fills the accompanying reporting checklist.

Usage (run from the repository root):
    python src/kl5_audit.py --input data/signs_1041.csv --out reports/main
    python src/kl5_audit.py --demo --out reports/demo
    python src/kl5_audit.py --selftest

Outputs (written to --out):
    audit_report.md       human-readable report + filled reporting checklist
    audit_report.json     machine-readable numbers
    path_spectrum.csv     per-grade pathway spectrum
    same_score_pairs.csv  per-grade same-score pair statistics
"""
from __future__ import print_function

import argparse
import json
import os
import sys
import tempfile
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import kl5_score as K  # noqa: E402

SIGN_COLS = ["JSN", "OST", "SCL", "DEF", "EIC"]
VERSION = "1.1.0"

# Reporting checklist (item, what to report, where it is in the manuscript,
# whether this tool computes it from the sign table alone).
CHECKLIST = [
    ("C1", "判读口径",
     "七项征象定义与 0–4 级档位（参照 OARSI 图谱）；判读者资质与盲法安排",
     "方法·影像判读", False),
    ("C2", "等级合成规则",
     "征象权重、证据强度映射、总分切点与低档/封顶规则；声明规则为专家先验、冻结",
     "方法·评分规则；补充材料 S4", False),
    ("C3", "规则与原文的偏离",
     "逐条列出合成规则相对 KL 1957 原文的偏离及理由",
     "补充材料 S4", False),
    ("C4", "层内路径谱",
     "各等级路径数 k、最大单路径占比、归一化熵 H/ln k，以及不确定性（bootstrap CI、同 n 零分布）",
     "结果·表 1；图 3；补充材料 S7", True),
    ("C5", "同分数结构距离",
     "同等级总分差不超过 0.02 的膝对之 L1 距离均值与主要证据不同率（精确同分/近同分分层）",
     "结果·图 4、图 6", True),
    ("C6", "外部复现",
     "不同中心/设备、同一判读者下的同类指标",
     "结果·外部复现队列", True),
    ("C7", "规则稳健性",
     "权重、主证据候选集、切点与路径编码扰动下的指标变化",
     "结果·扰动敏感性；补充材料 S11、补充表 S6", False),
    ("C8", "读者内可靠性",
     "同一读者盲法复判的等级与逐征象 QWK/κ",
     "结果·读者内一致性", False),
    ("C9", "读者间可靠性",
     "独立读者判读与跨读者体系复判的 QWK/κ、等级迁移方向",
     "结果·读者间一致性、跨读者体系复判", False),
    ("C10", "模型评价",
     "随机种子波动、模型间方差分解、损失/类别均衡对照、校准（ECE/Brier/NLL）与逐类召回",
     "结果·AI 评价各节；补充表 S4、S5", False),
    ("C11", "探索性分析标注",
     "事后、小样本或未校正的关联须标明探索性",
     "结果·逐图探索性分析", False),
    ("C12", "可复算产物",
     "代码、数据字典、一键复现与审计命令、报告清单",
     "数据/代码可用性；仓库", True),
]


def load_table(path):
    df = pd.read_csv(path)
    cols = {c.upper(): c for c in df.columns}
    missing = [c for c in SIGN_COLS if c.upper() not in cols]
    if missing:
        raise SystemExit("missing required columns: " + ", ".join(missing))
    df = df.rename(columns={cols[c.upper()]: c for c in SIGN_COLS})
    for c in SIGN_COLS:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
        if df[c].min() < 0 or df[c].max() > 4:
            raise SystemExit("column %s has values outside 0-4" % c)
    return df


def compute(df):
    vecs = df[SIGN_COLS].values
    S = np.array([K.score(v) for v in vecs], dtype=float)
    grade = np.array([K.kl(v) for v in vecs], dtype=int)
    path = np.array([K.path(v) for v in vecs])
    primary = np.array([K.primary(v) for v in vecs])
    return S, grade, path, primary


def consistency(df, S, grade, path, primary):
    out = {}
    if "S" in df.columns:
        stored = pd.to_numeric(df["S"], errors="coerce").values
        d = np.abs(stored - S)
        ok = np.isfinite(d)
        out["S"] = {"n_compared": int(ok.sum()),
                    "max_abs_diff": float(np.nanmax(d[ok])) if ok.any() else None,
                    "n_diff_gt_1e-3": int((d[ok] > 1e-3).sum())}
    if "kl_synthetic" in df.columns:
        stored = pd.to_numeric(df["kl_synthetic"], errors="coerce").values
        out["kl_synthetic"] = {"n_compared": int(np.isfinite(stored).sum()),
                               "n_mismatch": int((stored != grade).sum())}
    if "path" in df.columns:
        stored = df["path"].astype(str).values
        out["path"] = {"n_mismatch": int((stored != path).sum())}
    if "primary" in df.columns:
        stored = df["primary"].astype(str).values
        out["primary"] = {"n_mismatch": int((stored != primary).sum())}
    return out


def entropy_norm(paths):
    c = Counter(paths)
    if len(c) <= 1:
        return 0.0, 0.0
    p = np.array(list(c.values()), dtype=float) / len(paths)
    h = float(-(p * np.log(p)).sum())
    return h, float(h / np.log(len(c)))


def spectrum(grade, path, g):
    sub = path[grade == g]
    n = len(sub)
    if n == 0:
        return None
    c = Counter(sub)
    dom, n_dom = c.most_common(1)[0]
    h, hn = entropy_norm(sub)
    return {"grade": int(g), "n": int(n), "paths": int(len(c)),
            "dominant_path": dom, "pmax": float(n_dom / n),
            "entropy": h, "hnorm": hn}


def same_score(grade, S, path, primary, g, tol=0.02):
    idx = np.where(grade == g)[0]
    out = {"grade": int(g), "n": int(len(idx)), "pairs": 0, "l1_mean": None,
           "primary_diff": None, "exact_pairs": 0, "exact_l1_mean": None,
           "exact_primary_diff": None, "near_pairs": 0, "near_l1_mean": None,
           "near_primary_diff": None}
    if len(idx) < 2:
        return out
    iu = np.triu_indices(len(idx), 1)
    d = np.abs(S[idx][iu[0]] - S[idx][iu[1]])
    sel = d <= tol
    a, b = idx[iu[0][sel]], idx[iu[1][sel]]
    code = np.array([[int(x) for x in p.split("-")] for p in path])
    out["pairs"] = int(a.size)
    if a.size == 0:
        return out
    L = np.abs(code[a] - code[b]).sum(1)
    out["l1_mean"] = float(L.mean())
    out["primary_diff"] = float((primary[a] != primary[b]).mean())
    dd = d[sel]
    exact = dd < 1e-9
    near = (~exact) & (dd <= tol)
    for name, m in (("exact", exact), ("near", near)):
        out[name + "_pairs"] = int(m.sum())
        if m.any():
            out[name + "_l1_mean"] = float(L[m].mean())
            out[name + "_primary_diff"] = float((primary[a[m]] != primary[b[m]]).mean())
    return out


def rarefaction_null(grade, path, g, size, draws, seed=20261228):
    """Path count expected at a smaller sample size (null for sample-size effects)."""
    sub = path[grade == g]
    if len(sub) == 0 or size <= 0 or size > len(sub) or draws <= 0:
        return None
    rng = np.random.RandomState(seed)
    counts = []
    for _ in range(draws):
        counts.append(len(set(rng.choice(sub, size=size, replace=False))))
    counts = np.array(counts, float)
    return {"size": int(size), "draws": int(draws),
            "mean_paths": float(counts.mean()),
            "lo": float(np.percentile(counts, 2.5)),
            "hi": float(np.percentile(counts, 97.5))}


def fmt_pct(x):
    return "NA" if x is None else "%.1f%%" % (100.0 * x)


def fmt3(x):
    return "NA" if x is None else "%.3f" % x


def build_report(df, input_name, tol, null_draws, null_size):
    S, grade, path, primary = compute(df)
    grades = sorted(int(g) for g in np.unique(grade))
    spec = [spectrum(grade, path, g) for g in grades]
    ss = [same_score(grade, S, path, primary, g, tol) for g in grades]
    null = {}
    if null_draws > 0:
        for g in grades:
            if g in (2, 3) and (grade == g).sum() > 0:
                r = rarefaction_null(grade, path, g, null_size or min(160, int((grade == g).sum())),
                                     null_draws)
                if r is not None:
                    null[str(g)] = r
    cons = consistency(df, S, grade, path, primary)
    dist = {str(g): int((grade == g).sum()) for g in grades}
    report = {
        "tool": "kl5_audit.py", "version": VERSION,
        "input": os.path.basename(input_name),
        "n": int(len(df)), "tol": float(tol),
        "grade_distribution": dist,
        "spectrum": spec,
        "same_score": ss,
        "rarefaction_null": null,
        "consistency_with_stored_columns": cons,
    }
    return report


def checklist_rows(report):
    auto_note = "自动计算（见上表）"
    rows = []
    for cid, item, detail, where, auto in CHECKLIST:
        rows.append((cid, item, detail, where, auto_note if auto else "需作者提供/另附数据"))
    return rows


def render_markdown(report, out_dir):
    L = []
    L.append("# KL5 label audit report")
    L.append("")
    L.append("- input: `%s`  (n = %d)" % (report["input"], report["n"]))
    L.append("- tolerance for same-score pairs: |dS| <= %.3f" % report["tol"])
    L.append("- tool: %s v%s" % (report["tool"], report["version"]))
    L.append("")
    L.append("## 1. Grade distribution")
    L.append("")
    L.append("| Grade | n | share |")
    L.append("|---|---:|---:|")
    for g, n in report["grade_distribution"].items():
        L.append("| KL%s | %d | %.1f%% |" % (g, n, 100.0 * n / report["n"]))
    L.append("")
    L.append("## 2. Within-grade pathway spectrum")
    L.append("")
    L.append("| Grade | n | paths k | dominant path | pmax | H | H/ln k |")
    L.append("|---|---:|---:|---|---:|---:|---:|")
    for r in report["spectrum"]:
        if r is None:
            continue
        L.append("| KL%d | %d | %d | %s | %s | %s | %s |" % (
            r["grade"], r["n"], r["paths"], r["dominant_path"],
            fmt_pct(r["pmax"]), fmt3(r["entropy"]), fmt3(r["hnorm"])))
    L.append("")
    L.append("## 3. Same-score structural distance")
    L.append("")
    L.append("| Grade | pairs | L1 mean | primary differs | exact pairs | exact L1 | exact differs | near pairs | near L1 | near differs |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in report["same_score"]:
        L.append("| KL%d | %d | %s | %s | %d | %s | %s | %d | %s | %s |" % (
            r["grade"], r["pairs"], fmt3(r["l1_mean"]), fmt_pct(r["primary_diff"]),
            r["exact_pairs"], fmt3(r["exact_l1_mean"]), fmt_pct(r["exact_primary_diff"]),
            r["near_pairs"], fmt3(r["near_l1_mean"]), fmt_pct(r["near_primary_diff"])))
    L.append("")
    if report["rarefaction_null"]:
        L.append("## 4. Rarefaction null (expected path count at a smaller n)")
        L.append("")
        L.append("| Grade | subsample size | draws | mean paths | 95% interval |")
        L.append("|---|---:|---:|---:|---|")
        for g, r in report["rarefaction_null"].items():
            L.append("| KL%s | %d | %d | %.1f | %.1f–%.1f |" % (
                g, r["size"], r["draws"], r["mean_paths"], r["lo"], r["hi"]))
        L.append("")
    cons = report["consistency_with_stored_columns"]
    if cons:
        L.append("## 5. Self-check against stored columns")
        L.append("")
        L.append("| Column | n compared | max abs diff | mismatches |")
        L.append("|---|---:|---:|---:|")
        if "S" in cons:
            L.append("| S | %d | %.2e | %d (>1e-3) |" % (
                cons["S"]["n_compared"], cons["S"]["max_abs_diff"] or 0.0,
                cons["S"]["n_diff_gt_1e-3"]))
        if "kl_synthetic" in cons:
            L.append("| kl_synthetic | %d | - | %d |" % (
                cons["kl_synthetic"]["n_compared"], cons["kl_synthetic"]["n_mismatch"]))
        if "path" in cons:
            L.append("| path | %d | - | %d |" % (report["n"], cons["path"]["n_mismatch"]))
        if "primary" in cons:
            L.append("| primary | %d | - | %d |" % (report["n"], cons["primary"]["n_mismatch"]))
        L.append("")
    L.append("## 6. Reporting checklist (filled)")
    L.append("")
    L.append("| ID | Item | What to report | Manuscript location | This tool |")
    L.append("|---|---|---|---|---|")
    for cid, item, detail, where, note in checklist_rows(report):
        L.append("| %s | %s | %s | %s | %s |" % (cid, item, detail, where, note))
    L.append("")
    L.append("_Notes: the audit covers the label-side metrics that can be derived from the sign table alone. "
             "Reader reliability (C8-C9) and rule perturbations (C7) need additional data and are not computed here._")
    L.append("")
    md = "\n".join(L)
    with open(os.path.join(out_dir, "audit_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def run(input_path, out_dir, tol=0.02, null_draws=0, null_size=None, quiet=False):
    df = load_table(input_path)
    os.makedirs(out_dir, exist_ok=True)
    report = build_report(df, input_path, tol, null_draws, null_size)
    with open(os.path.join(out_dir, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    render_markdown(report, out_dir)
    pd.DataFrame([r for r in report["spectrum"] if r]).to_csv(
        os.path.join(out_dir, "path_spectrum.csv"), index=False, encoding="utf-8")
    pd.DataFrame(report["same_score"]).to_csv(
        os.path.join(out_dir, "same_score_pairs.csv"), index=False, encoding="utf-8")
    if not quiet:
        print("kl5_audit v%s  input=%s  n=%d" % (VERSION, os.path.basename(input_path), report["n"]))
        for r in report["spectrum"]:
            if r:
                print("  KL%d n=%d paths=%d pmax=%.1f%% H/lnk=%.3f" % (
                    r["grade"], r["n"], r["paths"], 100 * r["pmax"], r["hnorm"]))
        for r in report["same_score"]:
            if r["pairs"]:
                print("  KL%d pairs=%d L1=%.3f primary_diff=%.1f%%" % (
                    r["grade"], r["pairs"], r["l1_mean"], 100 * r["primary_diff"]))
        print("written: %s" % os.path.join(out_dir, "audit_report.md"))
    return report


def selftest():
    # 1) known score/grade cases from kl5_score
    cases = [([0, 0, 0, 0, 0], 0), ([1, 1, 1, 0, 1], 1), ([3, 3, 4, 3, 3], 4)]
    for s, exp in cases:
        got = K.kl(s)
        if got != exp:
            raise SystemExit("selftest failed: %s -> %d, expected %d" % (s, got, exp))
    # 2) audit the synthetic demo table
    demo = os.path.join(ROOT, "demo", "synthetic_signs.csv")
    if not os.path.exists(demo):
        raise SystemExit("selftest failed: demo/synthetic_signs.csv not found")
    tmp = tempfile.mkdtemp(prefix="kl5_audit_")
    rep = run(demo, tmp, quiet=True)
    s2 = [r for r in rep["spectrum"] if r and r["grade"] == 2][0]
    if s2["paths"] < 5 or s2["n"] < 20:
        raise SystemExit("selftest failed: demo KL2 spectrum too small")
    if not os.path.exists(os.path.join(tmp, "audit_report.md")):
        raise SystemExit("selftest failed: report not written")
    print("selftest ok (score cases + demo audit)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="KL5 label audit: from five ordinal signs to a label-audit report")
    ap.add_argument("--input", help="CSV with columns JSN, OST, SCL, DEF, EIC (0-4)")
    ap.add_argument("--demo", action="store_true", help="use demo/synthetic_signs.csv")
    ap.add_argument("--out", default="reports", help="output directory (default: reports)")
    ap.add_argument("--tol", type=float, default=0.02, help="|dS| tolerance for same-score pairs")
    ap.add_argument("--null-draws", type=int, default=0, help="rarefaction draws (0 = off)")
    ap.add_argument("--null-size", type=int, default=None, help="subsample size for rarefaction")
    ap.add_argument("--selftest", action="store_true", help="run internal self-test")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if args.demo:
        path = os.path.join(ROOT, "demo", "synthetic_signs.csv")
    elif args.input:
        path = args.input
    else:
        ap.error("one of --input or --demo is required")
    if not os.path.exists(path):
        raise SystemExit("input not found: %s" % path)
    run(path, args.out, tol=args.tol, null_draws=args.null_draws, null_size=args.null_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
