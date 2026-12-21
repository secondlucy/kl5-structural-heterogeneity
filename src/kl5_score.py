# -*- coding: utf-8 -*-
"""KL5 判读口径的**唯一权威实现**（S 值 / KL 等级 / 路径编码）

所有脚本都应该 import 这里，不要再各写一份。
实现与 `formula_check.py` / `pathspec_adult.py` 逐字对齐：
  1,041 张复算 S 最大误差 0.005、KL 一致率 100%（12-14 验证）。

口径要点
  · EV_MAP 是"该档的证据强度"，EV_W 是该征象的权重
  · 主证据 pri = JSN、OST（恒定）+ EIC（仅当 EIC>=2，作为中央骨赘主证据）
  · 协同项 = 除主证据最大值那一项外，其余 e>0 的加权均值 × 0.35
  · bonus：JSN>=3 且 DEF>=3 → +1.0；JSN==2 且 OST>=2 且 SCL>=3 → +0.4
  · S 按 1/2/3/4 切级，再套三条低档规则与两条 JSN 封顶规则
  · 路径编码 to3：0-1→0，2→1，3-4→2（四轴 JSN/OST/SCL/EIC 拼成 "a-b-c-d"）
  · 主证据（路径谱用）= 四轴原始档位 argmax，全 0 → none
"""
import numpy as np

SIGNS = ["JSN", "OST", "SCL", "DEF", "EIC"]
KEY = ["jsn", "ost", "scl", "dfm", "eic", "loo", "ali"]      # 内部顺序（含未参与判定的 loo/ali）
IDX = {k: i for i, k in enumerate(KEY)}
AXIS = [0, 1, 2, 4]                                          # 路径谱四轴在 SIGNS 里的下标

EV_MAP = {
    "jsn": [0, 1.0, 1.6, 3.0, 4.0],
    "ost": [0, 1.0, 2.0, 2.5, 2.5],
    "scl": [0, 1.0, 1.0, 2.0, 2.5],
    "dfm": [0, 0.0, 0.0, 2.0, 2.5],
    "eic": [0, 1.0, 2.0, 2.0, 2.0],
    "loo": [0, 0.0, 1.0, 1.0, 1.0],
    "ali": [0, 0.0, 1.0, 1.0, 1.0],
}
EV_W = {"jsn": 3.0, "ost": 2.5, "scl": 2.0, "dfm": 2.0, "eic": 1.5, "loo": 0.6, "ali": 0.6}


def detail(s):
    """s = [JSN,OST,SCL,DEF,EIC]（0–4）；返回 (S, 主证据项名)

    内部补两位 loo/ali=0：判读卡只判 5 项，而原公式有 7 项。
    已证 5 项与 7 项算出的 S/KL 完全等价（1,041 张 0 变化），因为 loo/ali 在
    EV_MAP 里 0/1 档证据强度都是 0，只在 >=2 时才进协同项。
    """
    s = [int(v) for v in s] + [0, 0]
    e = {k: EV_MAP[k][s[IDX[k]]] for k in KEY}

    pri = ["jsn", "ost"]
    if s[4] >= 2:                      # EIC>=2 才算中央骨赘主证据
        pri.append("eic")

    mx, kmax = 0.0, "jsn"
    for k in pri:
        if e[k] > mx:
            mx, kmax = e[k], k

    num = den = 0.0
    for k in KEY:
        if k == kmax or e[k] <= 0:
            continue
        num += EV_W[k] * e[k]
        den += EV_W[k]
    coop = 0.35 * num / den if den > 0 else 0.0

    bonus = 0.0
    if s[0] >= 3 and s[3] >= 3:
        bonus += 1.0
    if s[0] == 2 and s[1] >= 2 and s[2] >= 3:
        bonus += 0.4
    return mx + coop + bonus, kmax


def score(s):
    return detail(s)[0]


def kl(s):
    """S → KL 0–4（含低档规则与 JSN 封顶）"""
    s = [int(v) for v in s]
    S = score(s)
    g = 0 if S < 1 else 1 if S < 2 else 2 if S < 3 else 3 if S < 4 else 4
    if g >= 3 and s[0] < 2:            # 间隙没到 2 分，不能算 3 以上
        g = 2
    if g >= 4 and s[0] < 3:            # 间隙没到 3 分，不能算 4
        g = 3
    if g <= 1:
        if s[1] == 0 and s[0] <= 1:
            g = 0
        elif s[1] == 1 and s[0] <= 1:
            g = 1
        elif s[1] == 0 and s[0] == 2:
            g = 1
    return g


def to3(v):
    v = int(v)
    return 0 if v <= 1 else (1 if v == 2 else 2)


def path(s):
    """四轴 to3 编码拼成 'a-b-c-d'（JSN-OST-SCL-EIC）"""
    s = [int(v) for v in s]
    return "-".join(str(to3(s[i])) for i in AXIS)


def primary(s):
    """路径谱用的主证据 = 四轴原始档位 argmax（相等取先出现，全 0 → none）"""
    s = [int(v) for v in s]
    v = [s[i] for i in AXIS]
    if max(v) <= 0:
        return "none"
    return ["JSN", "OST", "SCL", "EIC"][int(np.argmax(v))]


def four_criteria(s):
    """KL 1957 的 G4 四项：JSN≥3 且 OST≥3 且 SCL≥3 且 DEF≥3"""
    s = [int(v) for v in s]
    return s[0] >= 3 and s[1] >= 3 and s[2] >= 3 and s[3] >= 3


def same_score_stats(S, paths, prims, tol=0.02):
    """层内同分数对：|ΔS|≤tol 的配对，返回 (对数, 平均 L1 距离, 主证据不同率)"""
    idx = np.arange(len(S))
    if idx.size < 2:
        return 0, float("nan"), float("nan")
    iu = np.triu_indices(idx.size, 1)
    sel = np.abs(S[iu[0]] - S[iu[1]]) <= tol
    if not sel.any():
        return 0, float("nan"), float("nan")
    a, b = iu[0][sel], iu[1][sel]
    # 注意：paths 里的数字**已经是 to3 编码后的 0/1/2**，不能再套一次 to3
    #（曾因二次编码把 L1 均值压低到 0.63，正确值 1.79；2026-12-16 修正）
    code = np.array([[int(x) for x in p.split("-")] for p in paths])
    L = np.abs(code[a] - code[b]).sum(1)
    pd_ = float((np.array(prims)[a] != np.array(prims)[b]).mean())
    return int(a.size), float(L.mean()), pd_


if __name__ == "__main__":
    # 冒烟：几个已知档位的 S/KL
    cases = [
        ([0, 0, 0, 0, 0], 0.0, 0),
        ([1, 1, 1, 0, 1], None, 1),
        ([3, 3, 4, 3, 3], None, 4),
    ]
    for s, expS, expKL in cases:
        got_S, km = detail(s)
        print("五项 %-16s S=%.3f  KL=%d  (主证据 %s)%s"
              % ("/".join(map(str, s)), got_S, kl(s), km,
                 "" if expKL is None else ("  ✓" if kl(s) == expKL else "  ✗ 期望 %d" % expKL)))
    print("\n路径编码示例: [3,3,4,3,3] →", path([3, 3, 4, 3, 3]), " 主证据:", primary([3, 3, 4, 3, 3]))
    print("四项达标: [3,3,4,3,3] →", four_criteria([3, 3, 4, 3, 3]),
          " [3,3,4,0,3] →", four_criteria([3, 3, 4, 0, 3]))
