"""Recover the Week 7 smearing calibrations using its original inner folds."""

import argparse
import fcntl
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold

import week8_catboost_loss_experiment as week8


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results/week9/error_diagnostics/v1"
WEEK7 = PROJECT / "results/week7/final_diagnostics/v1"
CACHE = RESULTS / "week7_calibration_replay.json"


def fit_calibration(fold, x_train, log_wages, categorical, params, protocol):
    start = time.monotonic()
    inner = KFold(
        n_splits=protocol["inner_folds"], shuffle=True, random_state=protocol["inner_seed"]
    )
    oof_log = np.full(len(x_train), np.nan)
    for fit_rows, calibration_rows in inner.split(x_train):
        model = CatBoostRegressor(
            **params, loss_function="RMSE", random_seed=protocol["search_seed"],
            thread_count=1, verbose=False, allow_writing_files=False,
        )
        model.fit(x_train.iloc[fit_rows], log_wages[fit_rows], cat_features=categorical)
        oof_log[calibration_rows] = model.predict(x_train.iloc[calibration_rows])
    if not np.isfinite(oof_log).all():
        raise ValueError(f"Incomplete inner predictions for fold {fold}.")
    exp_residual = np.exp(log_wages - oof_log)
    cutoffs = np.unique(np.quantile(oof_log, [0.20, 0.40, 0.60, 0.80]))
    if len(cutoffs) != 4:
        raise ValueError(f"Expected four distinct calibration cutoffs in fold {fold}.")
    quintiles = np.searchsorted(cutoffs, oof_log, side="right")
    grouped = pd.Series(exp_residual).groupby(quintiles).agg(["mean", "size"])
    if grouped.index.tolist() != list(range(5)):
        raise ValueError(f"Expected five calibration groups in fold {fold}.")
    return fold, {
        "global_factor": float(exp_residual.mean()),
        "log_cutoffs": cutoffs.tolist(),
        "conditional_factors": grouped["mean"].tolist(),
        "calibration_rows": grouped["size"].tolist(),
    }, time.monotonic() - start


def validate_factors(fold, recovered, archived):
    prior = archived.loc[fold].sort_index()
    np.testing.assert_allclose(
        recovered["conditional_factors"], prior["Factor"], rtol=0, atol=1e-9,
        err_msg=f"Conditional factors differ from Week 7 in fold {fold}.",
    )
    np.testing.assert_array_equal(recovered["calibration_rows"], prior["Calibration rows"])
    np.testing.assert_allclose(
        recovered["global_factor"],
        np.average(prior["Factor"], weights=prior["Calibration rows"]),
        rtol=0, atol=1e-9,
    )
    if not np.isfinite(recovered["log_cutoffs"]).all() or not np.all(
        np.diff(recovered["log_cutoffs"]) > 0
    ):
        raise ValueError(f"Invalid calibration cutoffs in fold {fold}.")


def replay(workers):
    archive, _, protocol, week6, features, wages, splits, _, setup_hash, data_hash = week8.setup()
    frame = week6["prepare_catboost_frame"](features)
    categorical = week6["CATBOOST_CATEGORICAL_FEATURES"]
    settings = {}
    for fold in range(1, len(splits) + 1):
        file = archive / f"nested_cv/outer_fold_{fold:02d}/candidate_summary.csv"
        candidates = pd.read_csv(file)
        entry = candidates.loc[
            candidates["Model"].eq("CatBoost") & candidates["Target"].eq("ln(G8)"), "Best Params"
        ]
        settings[str(fold)] = json.loads(week8.settings_key(entry.item()))

    factor_file = WEEK7 / "conditional_smearing_factors.csv"
    reference = pd.read_csv(factor_file).set_index(["Fold", "Predicted-wage quintile (0=lowest)"])
    inputs = {
        "development_sha256": data_hash,
        "loader_setup_sha256": setup_hash,
        "week7_factors_sha256": week8.digest(factor_file),
        "settings_by_fold": settings,
        "inner_folds": protocol["inner_folds"],
        "inner_seed": protocol["inner_seed"],
        "model_seed": protocol["search_seed"],
        "versions": {package: version(package) for package in ("catboost", "numpy", "scikit-learn")},
    }
    checkpoint = week8.read_json(CACHE) if CACHE.exists() else {"inputs": inputs, "folds": {}}
    if checkpoint["inputs"] != inputs:
        raise ValueError("The calibration cache belongs to different inputs.")
    for fold, recovered in checkpoint["folds"].items():
        validate_factors(int(fold), recovered, reference)

    jobs = [
        (fold, frame.iloc[train], np.log(wages.iloc[train].to_numpy()),
         categorical, settings[str(fold)], protocol)
        for fold, (train, _) in enumerate(splits, 1) if str(fold) not in checkpoint["folds"]
    ]
    if jobs:
        print(f"Replaying the three archived inner fits in each of {len(jobs)} folds.", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            pending = [executor.submit(fit_calibration, *job) for job in jobs]
            for future in as_completed(pending):
                fold, recovered, seconds = future.result()
                validate_factors(fold, recovered, reference)
                checkpoint["folds"][str(fold)] = recovered
                week8.save_json(checkpoint, CACHE)
                print(f"Fold {fold}: reproduced all five Week 7 conditional factors ({seconds:.1f}s).", flush=True)
    print(f"Verified {len(checkpoint['folds'])} archived calibration folds.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        replay(args.workers)


if __name__ == "__main__":
    main()
