"""Experiment 5. How close can any model get when it sees only the nine characteristics?

Employees who share all nine recorded values must receive the same prediction. Let D be the mean
absolute pay difference between two different employees with the same profile. If they are
independent draws from the pay distribution of that profile, the smallest mean absolute error m
that any prediction rule can reach for them satisfies  D/2 <= m <= D:
  upper limit: the median minimises the expected absolute error, so it does no worse than using
               the other employee's pay as the prediction;
  lower limit: |a - b| <= |a - c| + |b - c| for every fixed prediction c.
The limits need no model and no choice of wage distribution. They describe only employees whose
profile occurs more than once, which are not a random part of the sample. Nothing is trained.
Exact copies (all recorded fields equal, pay included) may be repeated records, so the limits are
also given with one record kept from each such set.
"""
import numpy as np
import pandas as pd
from .base import *

MODELS = ("Training_median", "Linear_log_L1", "XGBoost_log_L1")

def spread(y):
    """Mean |difference| from each employee to the others in the same profile."""
    return np.abs(y[:, None]-y[None, :]).sum(axis=1)/(len(y)-1)

def others(y):
    """Median pay of the other employees in the profile."""
    return np.array([np.median(np.delete(y, i)) for i in range(len(y))])

def limits(d, pred, rows, label, draws=4000, seed=1):
    x = d.x.iloc[rows]
    profile = x.groupby(list(x.columns), sort=False, observed=True).ngroup().to_numpy()
    size = np.bincount(profile)[profile]
    rows, profile = rows[size > 1], profile[size > 1]
    order = np.argsort(profile, kind="stable")
    rows, profile = rows[order], profile[order]
    blocks = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(profile))+1)
    y = d.y[rows]
    gap, median = np.empty(len(rows)), np.empty(len(rows))
    for b in blocks:
        gap[b], median[b] = spread(y[b]), others(y[b])
    err = {m: abs(pred[m].to_numpy()[rows]-y) for m in MODELS if m in pred}
    columns = dict(lower_limit=gap/2, upper_limit=gap, other_employees_median=abs(median-y), **err)
    table = np.column_stack(list(columns.values()))
    total = np.array([table[b].sum(axis=0) for b in blocks])
    count = np.array([len(b) for b in blocks])
    rng = np.random.default_rng(seed)               # profiles are resampled whole
    boot = np.array([total[i].sum(axis=0)/count[i].sum() for i in
                     (rng.integers(0, len(blocks), len(blocks)) for _ in range(draws))])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return [dict(sample=label, profiles=len(blocks), employees=len(rows), profiles_of_two=int((count == 2).sum()),
                 measure=name, mae_rm=float(table[:, j].mean()), low95=float(low[j]), high95=float(high[j]))
            for j, name in enumerate(columns)]

def run():
    d = sample()
    pred = week10_predictions(d)
    everyone = np.arange(len(d.y))
    _, first = np.unique(d.exact, return_index=True)
    frame = save(limits(d, pred, everyone, "all repeated profiles") +
                 limits(d, pred, np.sort(first), "one record kept from each exact copy"), "exp5_profile_limits")
    print("\n实验 5：九个变量完全相同的员工（单位 RM）\n", frame.round(2).to_string(index=False))
    print("\n结果在", PUBLIC)

def main():
    run()
