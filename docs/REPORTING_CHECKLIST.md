# Reporting checklist for within-grade structural heterogeneity of composite KL grades

This checklist turns the manuscript's reporting recommendations into a short, checkable list.
It has two uses:

1. **For authors** preparing a study that uses a composite grade (KL or any rule-based composite of ordinal signs): report each item, or state why it does not apply.
2. **For reviewers/editors**: check whether a paper that claims grade-level performance or grade-based enrollment has reported the label-side evidence needed to interpret it.

Items marked **auto** are computed by `src/kl5_audit.py` from a five-sign table (JSN, OST, SCL, DEF, EIC; 0–4); the tool prints a filled copy of this checklist at the end of `audit_report.md`. The remaining items need additional data (reader repeats, rule perturbations, model predictions) and are not computed by the tool.

| ID | Item | What to report | Manuscript location | Tool |
|---|---|---|---|---|
| C1 | 判读口径 | 七项征象定义与 0–4 级档位（参照 OARSI 图谱）；判读者资质与盲法安排 | 方法·影像判读 | 需作者提供 |
| C2 | 等级合成规则 | 征象权重、证据强度映射、总分切点与低档/封顶规则；声明规则为专家先验、冻结 | 方法·评分规则；补充材料 S4 | 需作者提供 |
| C3 | 规则与原文的偏离 | 逐条列出合成规则相对 KL 1957 原文的偏离及理由 | 补充材料 S4 | 需作者提供 |
| C4 | 层内路径谱 | 各等级路径数 k、最大单路径占比、归一化熵 H/ln k，以及不确定性（bootstrap CI、同 n 零分布） | 结果·表 1；图 3 | **auto** |
| C5 | 同分数结构距离 | 同等级总分差不超过 0.02 的膝对之 L1 距离均值与主要证据不同率（精确同分/近同分分层） | 结果·图 4、图 6 | **auto** |
| C6 | 外部复现 | 不同中心/设备、同一判读者下的同类指标 | 结果·外部复现队列 | **auto**（需外部表） |
| C7 | 规则稳健性 | 权重、主证据候选集、切点与路径编码扰动下的指标变化 | 结果·扰动敏感性；补充材料 S11、补充表 S6 | 需作者提供 |
| C8 | 读者内可靠性 | 同一读者盲法复判的等级与逐征象 QWK/κ | 结果·读者内一致性 | 需作者提供 |
| C9 | 读者间可靠性 | 独立读者判读与跨读者体系复判的 QWK/κ、等级迁移方向 | 结果·读者间一致性、跨读者体系复判 | 需作者提供 |
| C10 | 模型评价 | 随机种子波动、模型间方差分解、损失/类别均衡对照、校准（ECE/Brier/NLL）与逐类召回 | 结果·AI 评价各节；补充表 S4、S5 | 需作者提供 |
| C11 | 探索性分析标注 | 事后、小样本或未校正的关联须标明探索性 | 结果·逐图探索性分析 | 需作者提供 |
| C12 | 可复算产物 | 代码、数据字典、一键复现与审计命令、报告清单 | 数据/代码可用性；仓库 | **auto** |

## Run

```bash
python src/kl5_audit.py --input data/signs_1041.csv --out reports/main
python src/kl5_audit.py --demo --out reports/demo      # synthetic data, no restricted data needed
python src/kl5_audit.py --selftest
```

Outputs in `--out`: `audit_report.md` (numbers + filled checklist), `audit_report.json`, `path_spectrum.csv`, `same_score_pairs.csv`.
