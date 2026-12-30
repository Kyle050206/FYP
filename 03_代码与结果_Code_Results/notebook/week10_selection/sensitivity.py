"""Change one element at a time after the primary choices are locked."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from week10_methods.data import check
from week10_methods.duplicates import groups, keys, matched, schemas

from .controls import read, save
from .evaluate import aligned, evaluated, local, metrics
from .models import fit_boost
from .protocol import BOOST


def sensitivity_fit(job):
    with threadpool_limits(limits=1):
        d = local()
        scheme, k, a, params, trees = job
        survey = scheme == "survey"
        folds = d.fold if survey else schemas(d)[scheme]
        tr = np.flatnonzero(folds != k)
        va = np.flatnonzero(folds == k)
        model = fit_boost(d, tr, va, a, params, trees, weighted=survey)
        return scheme, k, va, model.predict(d.x.iloc[va])


def run(workers):
    choice = evaluated()
    d = local()
    arm = choice["arm"]
    check(arm in BOOST, "The selected linear method requires a separate survey protocol")
    base = aligned(d, "outer_predictions")[arm].to_numpy()
    f = schemas(d)
    table = keys(d)
    for key, name in [("all_15", "exact_15"), ("nonpay_13", "nonpay_13")]:
        ids = groups(table[key])
        check(not matched(ids, f[name]).any(), "Duplicate split across grouped folds")
    original = matched(groups(d.raw), d.fold)
    best = read("best_inner")
    opt = best.loc[best.arm.eq(arm)].set_index("scope")
    scenarios = ["survey", *f]
    pred = {s: np.full(len(d.y), np.nan) for s in scenarios}
    tasks = []
    for s in scenarios:
        for k in range(1, 6):
            row = opt.loc[k if s == "survey" else 0]
            tasks.append((s, k, arm, json.loads(row.parameters), int(row.rounds)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, k, idx, values in pool.map(sensitivity_fit, tasks):
            check(np.isnan(pred[s][idx]).all(), "Repeated predictions")
            pred[s][idx] = values
            print("Sensitivity", s, k, flush=True)
    info = []
    for k in range(6):
        ix = d.fold == k if k else None
        for training, p in [("equal", base), ("survey", pred["survey"])]:
            info.append(dict(arm=arm, fold=k, training=training, **metrics(d, p, ix)))
    save(pd.DataFrame(info), "weight_training")
    detail = []
    for name in f:
        check(np.isfinite(pred[name]).all(), "Missing grouped prediction")
        for cohort, mask in [
            ("All", None),
            ("Exact cross-fold matches", original),
            ("Other", ~original),
        ]:
            detail.append(
                dict(
                    arm=arm,
                    scheme=name,
                    cohort=cohort,
                    reassigned=int((f[name] != d.fold).sum()),
                    **metrics(d, pred[name], mask),
                )
            )
    save(pd.DataFrame(detail), "grouped_sensitivity")
    frame = pd.DataFrame(dict(source_row_id=d.x.index, fold=d.fold, **pred))
    save(frame, "sensitivity_predictions", True)
    print(
        pd.DataFrame(info)
        .head(2)[["training", "mae_rm", "weighted_mae_rm", "rmse_rm", "d10_mae_rm"]]
        .to_string(index=False)
    )
    print(
        pd.DataFrame(detail)
        .query("cohort=='All'")[["scheme", "mae_rm", "weighted_mae_rm", "rmse_rm", "d10_mae_rm"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args().workers)
