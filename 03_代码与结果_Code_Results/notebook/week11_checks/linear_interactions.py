"""Experiment 2. How much of the XGBoost gain can a linear wage equation with interactions recover?

Same equation, scale (log wages), loss (L1) and folds as the Week 10 additive model.
Two sets of interactions are added, separately and together:
  occupation x industry    one term per observed combination
  occupation x education   one term per occupation at each education threshold
The interaction terms carry an L1 penalty. The additive terms are never penalised.
The penalty is chosen by MAE in RM in the three inner folds. A penalty of 30 means that a
combination needs an imbalance of more than 30 employees before its term can leave zero, so
small groups fall back to the additive equation. "none" is the additive equation itself.
All three versions are reported, whatever the result.
"""
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from week10_f0.linear import Design, solve_lad
from .base import *

OCC, IND, EDU = "Occupation_Group", "Industry_Section", "Educational_Attainment"
VERSIONS = {"occupation_x_industry": (True, False),
            "occupation_x_education": (False, True),
            "both": (True, True)}
PENALTIES = (0.3, 1, 3, 10, 30, 100, 300)
ARM = "Linear_log_L1"

class Terms:
    """Interaction columns that exist in the training records."""
    def __init__(self, x, industry, education):
        self.jobs = sorted(set(zip(x[OCC], x[IND]))) if industry else []
        self.edu = [(o, k) for o in sorted(x[OCC].unique()) for k in (2, 3, 4)
                    if ((x[OCC] == o) & (x[EDU] >= k)).any()] if education else []

    def apply(self, x):
        o, i, e = x[OCC].to_numpy(), x[IND].to_numpy(), x[EDU].to_numpy()
        cols = [(o == a) & (i == b) for a, b in self.jobs] + [(o == a) & (e >= k) for a, k in self.edu]
        return np.column_stack(cols).astype(float)

def fit(base, extra, y, penalty):
    """Median regression with an L1 penalty on `extra`, solved exactly as a linear programme."""
    n, p, q = len(y), base.shape[1], extra.shape[1]
    design = np.block([[base, extra], [np.zeros((q, p)), np.eye(q)]])
    beta, _, _ = solve_lad(design, np.r_[y, np.zeros(q)], np.r_[np.ones(n), np.full(q, float(penalty))])
    return beta

def prepare(d, train, test, version):
    a, b = d.x.iloc[train], d.x.iloc[test]
    main, terms = Design.fit(a), Terms(a, *VERSIONS[version])
    return main.apply(a)[0], main.apply(b)[0], terms.apply(a), terms.apply(b)

def additive(d, train, test):
    main = Design.fit(d.x.iloc[train])
    beta, _, _ = solve_lad(main.apply(d.x.iloc[train])[0], np.log(d.y[train]), np.ones(len(train)))
    return np.exp(main.apply(d.x.iloc[test])[0] @ beta)

def mae(p, y):
    return float(np.mean(abs(p - y)))

def choose(d, k, version):
    """Inner folds only."""
    table = {pen: [] for pen in (*PENALTIES, "none")}
    for _, t, v in inner(d, k):
        a, b, za, zb = prepare(d, t, v, version)
        for pen in PENALTIES:
            table[pen].append(mae(np.exp(np.c_[b, zb] @ fit(a, za, np.log(d.y[t]), pen)), d.y[v]))
        table["none"].append(mae(additive(d, t, v), d.y[v]))
    means = {pen: float(np.mean(v)) for pen, v in table.items()}
    return min(means, key=means.get), means

def run():
    start = time.time()
    d = sample()
    old = week10_predictions(d)
    pred = {ARM: np.full(len(d.y), np.nan), **{v: np.full(len(d.y), np.nan) for v in VERSIONS}}
    inner_rows, picks = [], []
    for k in OUTER:
        t, v = parts(d, k)
        pred[ARM][v] = additive(d, t, v)
        for name in VERSIONS:
            best, means = choose(d, k, name)
            inner_rows += [dict(fold=k, version=name, penalty=q, inner_mae_rm=m) for q, m in means.items()]
            a, b, za, zb = prepare(d, t, v, name)
            if best == "none":
                pred[name][v], used = pred[ARM][v], 0
            else:
                beta = fit(a, za, np.log(d.y[t]), best)
                pred[name][v], used = np.exp(np.c_[b, zb] @ beta), int((abs(beta[a.shape[1]:]) > 1e-9).sum())
            picks.append(dict(fold=k, version=name, penalty=best, terms_offered=za.shape[1], terms_used=used,
                              at_edge=best in (PENALTIES[0],), outer_mae_rm=mae(pred[name][v], d.y[v])))
        print(f"外折 {k}/5 完成，用时 {time.time()-start:.0f} 秒", flush=True)
    check(np.allclose(pred[ARM], old[ARM], rtol=1e-6), "The additive model no longer matches Week 10")
    print("原线性模型与 Week 10 的预测一致。")
    pred["XGBoost_log_L1"] = old["XGBoost_log_L1"].to_numpy()

    summary = save([dict(model=m, **{c: s[c] for c in ("rows", "mae_rm", "rmse_rm", "r2", "bias_rm", "d10_mae_rm")})
                    for m, p in pred.items() for s in [scores(d, p)]], "exp2_scores")
    gap = summary.set_index("model").mae_rm
    total = gap[ARM] - gap["XGBoost_log_L1"]
    pairs = []
    for name in VERSIONS:
        pairs.append(dict(first=ARM, second=name, share_of_gap_pct=100*(gap[ARM]-gap[name])/total,
                          **compare(d, pred[ARM], pred[name])))
        pairs.append(dict(first=name, second="XGBoost_log_L1", share_of_gap_pct=100*(gap[name]-gap["XGBoost_log_L1"])/total,
                          **compare(d, pred[name], pred["XGBoost_log_L1"])))
    pairs.append(dict(first=ARM, second="XGBoost_log_L1", share_of_gap_pct=100.,
                      **compare(d, pred[ARM], pred["XGBoost_log_L1"])))
    pairs = save(pairs, "exp2_differences")
    save(inner_rows, "exp2_inner_scores")
    picks = save(picks, "exp2_choices")
    save(dict(source_row_id=d.x.index, fold=d.fold, **pred), "exp2_predictions", private=True)
    print("\n实验 2 结果（单位 RM）\n", summary.round(3).to_string(index=False))
    print("\n差距\n", pairs.iloc[:, :6].round(2).to_string(index=False))
    if picks.at_edge.any():
        print("\n说明：有的折选了最小的惩罚值 0.3，等于几乎不限制交互项，不需要再往下扩。")
    print(f"\n完成，用时 {time.time()-start:.0f} 秒。结果在 {PUBLIC}")
    return summary

def main():
    with threadpool_limits(limits=1):
        run()
