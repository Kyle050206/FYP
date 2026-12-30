"""Extend the raw/log and retransformation comparison across the Week 6 model families."""

import argparse
import fcntl
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

import week8_catboost_loss_experiment as week8
from week9_error_diagnostics import error_metrics


OUT = week8.PROJECT / "results/supervisor_feedback_review/v1"
CACHE = OUT / "_cross_family_cache"
WEEK7 = week8.PROJECT / "results/week7/final_diagnostics/v1"
FAMILIES = ("Decision Tree", "Random Forest", "XGBoost", "LightGBM")
ARMS = ("A Original G8", "Log with raw parameters", "Raw with log parameters",
        "B Direct exp", "C Duan smearing")
METRIC_LABELS = {"Mean error (RM)": "mean_error_rm", "MAE (RM)": "mae_rm", "RMSE (RM)": "rmse_rm"}


def estimator(name, seed, settings):
    if name == "Decision Tree":
        return DecisionTreeRegressor(random_state=seed, **settings)
    if name == "Random Forest":
        return RandomForestRegressor(random_state=seed, n_jobs=1, **settings)
    if name == "XGBoost":
        return XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=seed,
                            n_jobs=1, **settings)
    return LGBMRegressor(objective="regression", random_state=seed, n_jobs=1, verbosity=-1, **settings)


def predict(name, seed, settings, x_train, y_train, x_valid):
    fitted = estimator(name, seed, settings).fit(x_train, y_train)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
        return fitted.predict(x_valid)


def replay_fold(name, fold, seed, train_x, valid_x, y_train, inner, settings, saved_mae, filename):
    if filename.is_file():
        cache = week8.read_json(filename)
        return np.asarray(cache["predictions"]), cache["factor"], cache["replayed_inner_mae_rm"]
    print(f"{name} fold {fold}: comparing the two targets and parameter sets", flush=True)
    raw, log = settings
    log_train = np.log(y_train)
    residuals, scores = [], []
    for x, v, train_wages, valid_wages in inner:
        log_pred = predict(name, seed, log, x, np.log(train_wages), v)
        residuals.extend(np.log(valid_wages) - log_pred)
        scores.append(float(np.abs(np.exp(log_pred) - valid_wages).mean()))
    replayed_mae = float(np.mean(scores))
    np.testing.assert_allclose(replayed_mae, saved_mae, rtol=0, atol=0.05,
                               err_msg=f"{name} fold {fold} inner scores differ from the archive.")
    factor = float(np.exp(residuals).mean())
    a = predict(name, seed, raw, train_x, y_train, valid_x)
    b = np.exp(predict(name, seed, log, train_x, log_train, valid_x))
    log_raw, raw_log = b, a
    if raw != log:
        log_raw = np.exp(predict(name, seed, raw, train_x, log_train, valid_x))
        raw_log = predict(name, seed, log, train_x, y_train, valid_x)
    data = np.column_stack((a, log_raw, raw_log, b, factor * b))
    if not np.isfinite(data).all() or len(residuals) != len(y_train):
        raise ValueError("The archived design requires one calibration prediction per training record.")
    week8.save_json({"factor": factor, "replayed_inner_mae_rm": replayed_mae,
                    "predictions": data.tolist()}, filename)
    return data, factor, replayed_mae


def metrics_by_cohort(model, predictions):
    results = []
    for group, rows in (("All", predictions), ("D1", predictions.loc[predictions["decile"].eq(1)]),
                        ("D10", predictions.loc[predictions["decile"].eq(10)])):
        for method in ARMS:
            residual = rows[method] - rows["actual_rm"]
            results.append({
                "Model": model, "Group": group, "Method": method, "Rows": len(rows),
                **{label: error_metrics(residual)[field] for label, field in METRIC_LABELS.items()},
                "Underpredicted (%)": 100 * residual.lt(0).mean(),
            })
    return pd.DataFrame(results)


def decompose(metrics):
    summary = []
    for (family, group), rows in metrics.groupby(["Model", "Group"], sort=False):
        by_method = rows.set_index("Method")
        for measure in METRIC_LABELS:
            a, log_raw, raw_log, b, c = by_method.loc[list(ARMS), measure].to_numpy()
            scale_at_raw, scale_at_log = log_raw - a, b - raw_log
            scale = (scale_at_raw + scale_at_log) / 2
            parameters = ((raw_log - a) + (b - log_raw)) / 2
            np.testing.assert_allclose(scale + parameters, b - a, atol=1e-9)
            summary.append({
                "Model": family, "Group": group, "Metric": measure,
                "Raw to direct log": b - a,
                "Log minus raw at raw parameters": scale_at_raw,
                "Log minus raw at log parameters": scale_at_log,
                "Average target-scale contrast": scale, "Average parameter contrast": parameters,
                "Interaction contrast": scale_at_log - scale_at_raw,
                "Smearing adjustment with same log fit": c - b,
                "Raw to corrected log": c - a,
            })
    return pd.DataFrame(summary)


def run(workers):
    archive, _, protocol, week6, features, wages, folds, deciles, setup_hash, data_hash = week8.setup()
    candidates = [
        archive / f"nested_cv/outer_fold_{i:02d}/candidate_summary.csv" for i in range(1, len(folds) + 1)
    ]
    manifest = {
        "plan": "Replay archived Week 6 settings with both training targets and a training-only Duan factor.",
        "families_replayed": list(FAMILIES), "catboost_reference": "Week 7 fixed-parameter crossover",
        "development_rows": len(features), "folds": len(folds), "holdout_evaluated": False,
        "data_sha256": data_hash, "setup_sha256": setup_hash,
        "candidate_sha256": [week8.digest(p) for p in candidates], "code_sha256": week8.digest(Path(__file__)),
    }
    path = OUT / "retransformation_protocol.json"
    if path.is_file() and week8.read_json(path) != manifest:
        raise ValueError("The existing cross-family comparison has a different protocol.")
    week8.save_json(manifest, path)
    builder = week6["build_standard_preprocessor"]
    split = KFold(n_splits=protocol["inner_folds"], shuffle=True, random_state=protocol["inner_seed"])
    jobs = []
    for fold, (train, valid) in enumerate(folds, 1):
        x, v = week8.features_for_split(builder, features.iloc[train], features.iloc[valid])
        inner = []
        for ix, iv in split.split(train):
            a, b = train[ix], train[iv]
            xi, vi = week8.features_for_split(builder, features.iloc[a], features.iloc[b])
            inner.append((xi, vi, wages.iloc[a].to_numpy(), wages.iloc[b].to_numpy()))
        best = pd.read_csv(candidates[fold - 1]).set_index(["Model", "Target"])
        for family in FAMILIES:
            choices = [
                {k.split("__")[-1]: v for k, v in json.loads(best.loc[(family, target), "Best Params"]).items()}
                for target in week8.TARGETS
            ]
            job = (family, fold, protocol["search_seed"], x, v, wages.iloc[train].to_numpy(), inner,
                   choices, float(best.loc[(family, "ln(G8)"), "Inner CV MAE"]),
                   CACHE / f"{family.lower().replace(' ', '_')}_fold_{fold}.json")
            jobs.append(job)
    # Queue the costly forests first while the remaining work is prepared.
    jobs.sort(key=lambda job: job[0] != "Random Forest")
    results = {name: [] for name in FAMILIES}
    calibration = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(replay_fold, *job): job[:2] for job in jobs}
        for task in as_completed(pending):
            family, fold = pending[task]
            predictions, factor, score = task.result()
            ids = features.index[folds[fold - 1][1]]
            block = pd.DataFrame(predictions, index=ids, columns=ARMS)
            block["actual_rm"], block["decile"] = wages.loc[ids], deciles.loc[ids]
            results[family].append(block)
            calibration.append({"Model": family, "Fold": fold, "Duan factor": factor,
                                "Replayed log inner MAE (RM)": score})
            print(f"{family} fold {fold}: all predictions verified", flush=True)

    cat = pd.read_csv(WEEK7 / "factorial_metrics.csv").assign(Model="CatBoost")
    output = pd.concat([cat, *[
        metrics_by_cohort(family, pd.concat(blocks, verify_integrity=True).loc[features.index])
        for family, blocks in results.items()
    ]], ignore_index=True)
    previous = pd.read_csv(WEEK7 / "three_model_summary.csv")
    original = output.merge(previous, on=["Model", "Group", "Method", "Rows"], suffixes=("", "_archived"))
    if len(original) != len(previous):
        raise ValueError("The replay did not recover the established three-family comparison.")
    for metric in METRIC_LABELS:
        np.testing.assert_allclose(original[metric], original[f"{metric}_archived"], rtol=0, atol=0.05)
    week8.save_csv(output, OUT / "retransformation_metrics.csv")
    week8.save_csv(decompose(output), OUT / "retransformation_contrasts.csv")
    week8.save_csv(pd.DataFrame(calibration).sort_values(["Model", "Fold"]),
                   OUT / "cross_family_calibration.csv")
    print("Five-family comparison complete. The earlier CatBoost, LightGBM and Random Forest summary agrees.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.workers)
