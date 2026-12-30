"""Shared pieces: development records, original folds, scoring and output folders.

The data loader, the folds and the scoring function are the ones used in Week 10.
Only the 21,940 development records can be loaded. Nothing here opens the 5,485 reserved records.
"""
import json
import numpy as np
import pandas as pd
from week10_f0.data import P, PR, PUB, ROOT, check, parts, inner, scores, write
from week10_f0_study.common import sample

OUTER = (1, 2, 3, 4, 5)
SCOPES = (1, 2, 3, 4, 5, 0)          # 0 = selection on all development records
RESULTS = ROOT / "results/week11_checks/v1"
PUBLIC = RESULTS / "public"          # summaries, safe to share
PRIVATE = RESULTS / "private"        # one row per employee, keep on this computer
WEEK10 = PUB / "study_v1/task7"

def save(rows, name, private=False):
    frame = pd.DataFrame(rows)
    if not private:
        check("source_row_id" not in frame and len(frame) < 5000, "Employee rows must stay private")
    write((PRIVATE if private else PUBLIC) / f"{name}.csv", frame.to_csv(index=False))
    return frame

def week10_predictions(d):
    """Out-of-fold predictions from the Week 10 experiment, matched on the record position."""
    frame = pd.read_csv(PR / "study_v1/task7/oof.csv", float_precision="round_trip")
    frame = frame.set_index("source_row_id", verify_integrity=True).loc[d.x.index]
    check(np.array_equal(frame.fold, d.fold), "Folds differ from Week 10")
    return frame

def compare(d, first, second, draws=4000, seed=1):
    """MAE(first) - MAE(second). Positive means the second one is closer.
    The interval resamples employees and keeps the fitted models fixed."""
    gap = abs(first - d.y) - abs(second - d.y)
    rng = np.random.default_rng(seed)
    boot = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(draws)]
    low, high = np.percentile(boot, [2.5, 97.5])
    folds = [float(gap[d.fold == k].mean()) for k in OUTER]
    return dict(difference_rm=float(gap.mean()), low95=float(low), high95=float(high),
                folds_second_better=sum(v > 0 for v in folds),
                **{f"fold{k}": v for k, v in zip(OUTER, folds)})
