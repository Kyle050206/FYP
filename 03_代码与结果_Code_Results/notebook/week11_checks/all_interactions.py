"""Experiment 2b. The strongest version of the linear wage equation: every two-way interaction.

Experiment 2 added two sets of interactions that were picked after reading the SHAP results.
This version picks none by hand. It offers all 36 pairs of the nine characteristics, including
age and age squared with each of the others. The equation, log wages, L1 loss, folds and additive
terms are those of the Week 10 model. Each interaction column is scaled to unit standard deviation
in the training records, so that one L1 penalty treats rare and common groups alike, and the
penalty is chosen by MAE in RM in the three inner folds. Added after experiment 2 was read and
before any result of experiment 1 or 2b. The result is reported whatever it is.
"""
import os, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from week10_f0.linear import Design
from .base import *
from .linear_interactions import fit, additive, mae, ARM

PENALTIES = (10, 20, 40, 80, 160, 320)
NAME = "all_two_way"
FIELDS = ("Age", "Educational_Attainment", "State", "Strata", "Sex", "Ethnic_Group",
          "Marital_Status", "Occupation_Group", "Industry_Section")

def field(term):
    if term.startswith("age"):
        return "Age"
    if term.startswith("education"):
        return "Educational_Attainment"
    return next(f for f in FIELDS if term.startswith(f + "="))

class Pairs:
    """Products of the additive columns of two different characteristics."""
    def __init__(self, a, terms):
        names = [None if t == "intercept" else field(t) for t in terms]
        pairs = [(i, j) for i, j in combinations(range(len(terms)), 2)
                 if names[i] and names[j] and names[i] != names[j]]
        self.i, self.j = np.array(pairs).T
        spread = (a[:, self.i]*a[:, self.j]).std(axis=0)
        keep = spread > 1e-12                       # combinations that exist in the training records
        self.i, self.j, self.scale = self.i[keep], self.j[keep], spread[keep]

    def apply(self, a):
        return a[:, self.i]*a[:, self.j]/self.scale

@lru_cache(maxsize=1)
def records():
    return sample()

def split(k, j):
    d = records()
    return parts(d, k) if j == 0 else next((t, v) for i, t, v in inner(d, k) if i == j)

def solve(task):
    """One fit. j = 0 is the outer fold, 1 to 3 are the inner folds."""
    k, j, penalty = task
    with threadpool_limits(limits=1):
        d = records()
        t, v = split(k, j)
        if penalty == "none":
            return task, v, additive(d, t, v), 0, 0
        main = Design.fit(d.x.iloc[t])
        a, terms, _ = main.apply(d.x.iloc[t])
        b = main.apply(d.x.iloc[v])[0]
        pairs = Pairs(a, terms)
        beta = fit(a, pairs.apply(a), np.log(d.y[t]), penalty)
        used = int((abs(beta[a.shape[1]:]) > 1e-9).sum())
        return task, v, np.exp(np.c_[b, pairs.apply(b)] @ beta), len(pairs.i), used

def run(workers):
    start = time.time()
    d = records()
    old = week10_predictions(d)
    tasks = [(k, j, p) for k in OUTER for j in (1, 2, 3) for p in (*PENALTIES, "none")]
    table = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (task, v, p, _, _) in enumerate(pool.map(solve, tasks), 1):
            table[task] = mae(p, d.y[v])
            if n % 7 == 0:
                print(f"内层 {n}/{len(tasks)}，已用 {(time.time()-start)/60:.1f} 分钟", flush=True)
        means = {k: {p: float(np.mean([table[k, j, p] for j in (1, 2, 3)])) for p in (*PENALTIES, "none")} for k in OUTER}
        best = {k: min(means[k], key=means[k].get) for k in OUTER}
        save([dict(fold=k, penalty=p, inner_mae_rm=m) for k in OUTER for p, m in means[k].items()], "exp2b_inner_scores")
        pred, picks = np.full(len(d.y), np.nan), []
        for task, v, p, offered, used in pool.map(solve, [(k, 0, best[k]) for k in OUTER]):
            pred[v] = p
            picks.append(dict(fold=task[0], penalty=task[2], terms_offered=offered, terms_used=used,
                              at_edge=task[2] in (PENALTIES[0], PENALTIES[-1]), outer_mae_rm=mae(p, d.y[v])))
    check(np.isfinite(pred).all(), "Missing predictions")
    picks = save(picks, "exp2b_choices")
    models = {ARM: old[ARM].to_numpy(), NAME: pred, "XGBoost_log_L1": old["XGBoost_log_L1"].to_numpy()}
    summary = save([dict(model=m, **{c: s[c] for c in ("rows", "mae_rm", "rmse_rm", "r2", "bias_rm", "d10_mae_rm")})
                    for m, p in models.items() for s in [scores(d, p)]], "exp2b_scores")
    gap = summary.set_index("model").mae_rm
    total = gap[ARM] - gap["XGBoost_log_L1"]
    pairs = save([dict(first=a, second=b, share_of_gap_pct=100*(gap[a]-gap[b])/total, **compare(d, models[a], models[b]))
                  for a, b in ((ARM, NAME), (NAME, "XGBoost_log_L1"))], "exp2b_differences")
    save(dict(source_row_id=d.x.index, fold=d.fold, **{NAME: pred}), "exp2b_predictions", private=True)
    print("\n实验 2b 结果（单位 RM）\n", summary.round(3).to_string(index=False))
    print("\n差距\n", pairs.iloc[:, :6].round(2).to_string(index=False))
    print("\n每折选中的惩罚\n", picks.round(2).to_string(index=False))
    if picks.at_edge.any():
        print("\n注意：有的折选了最小或最大的惩罚，先把结果发给 Claude 看。")
    print(f"\n完成，用时 {(time.time()-start)/60:.0f} 分钟。结果在 {PUBLIC}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2)-2)))
    run(parser.parse_args().workers)
