"""Paired 2-by-2 development-fold comparison of CatBoost training objectives."""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold


PROJECT = Path(__file__).resolve().parents[1]
TARGETS = ("Original G8", "ln(G8)")
LOSSES = ("RMSE", "MAE")
SETTINGS = {"depth", "iterations", "learning_rate", "l2_leaf_reg"}
DEFAULT_ARCHIVE = Path.home() / "Documents/ChatGPT/FYP/.integrated_report_work/budget_evidence"
OUT = PROJECT / "results/week8/catboost_loss_comparison/v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_of(cell):
    return "".join(cell["source"])


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(frame, destination):
    draft = destination.with_suffix(".tmp")
    frame.to_csv(draft, index=False)
    draft.replace(destination)


def save_json(value, destination):
    draft = destination.with_suffix(".tmp")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    draft.replace(destination)


def setup():
    # Import only the previously verified development-only loader. Its notebook's
    # experiment execution, installation and result writers are never invoked here.
    file = PROJECT / "notebook/week8_adaptive_model_tuning.ipynb"
    cell = next(
        source_of(c) for c in read_json(file)["cells"]
        if c["cell_type"] == "code" and "def load_week6_setup(" in source_of(c)
    )
    loader = next(
        node for node in ast.parse(cell).body
        if isinstance(node, ast.FunctionDef) and node.name == "load_week6_setup"
    )
    namespace = {
        **globals(),
        "ARCHIVE_LOCATION": Path("results/week6/extended_nested_cv/v1"),
        "MODELS": ("Decision Tree", "Random Forest", "XGBoost", "LightGBM", "CatBoost"),
    }
    exec(compile(ast.Module(body=[loader], type_ignores=[]), str(file), "exec"), namespace)
    return namespace[loader.name](PROJECT)


def settings_key(value):
    settings = {k.split("__")[-1]: v for k, v in json.loads(value).items()}
    if set(settings) != SETTINGS:
        raise ValueError(f"Unexpected CatBoost setting fields: {set(settings)}")
    return json.dumps(settings, sort_keys=True)


def inner_archives(archive, budget, fold, target):
    suffix = "original_g8" if target == "Original G8" else "ln_g8"
    prefix = archive / f"nested_cv/outer_fold_{fold:02d}/inner_search_results/catboost__{suffix}.csv"
    extension = budget / f"candidates/fold_{fold:02d}__catboost__{suffix}.csv"
    scores = {}
    for row in csv_rows(prefix):
        scores[settings_key(row["params_json"])] = tuple(
            -float(row[f"split{i}_test_MAE"]) for i in range(3)
        )
    if len(scores) != 24:
        raise ValueError("Unexpected size of the first 24 candidates.")
    for row in csv_rows(extension):
        key = settings_key(row["Parameters"])
        if key in scores:
            raise ValueError("Candidate repeated in the budget extension.")
        scores[key] = tuple(float(row[f"Inner split {i} MAE"]) for i in (1, 2, 3))
    if len(scores) != 48 or min(v for s in scores.values() for v in s) <= 0:
        raise ValueError("Incomplete or invalid archived scores.")
    return scores


def criterion(scores):
    return float(np.mean(scores))


def fit_predict(train, valid, y_train, cat_features, seed, scale, loss, settings):
    fitted = CatBoostRegressor(
        **json.loads(settings), loss_function=loss, random_seed=seed,
        thread_count=1, verbose=False, allow_writing_files=False,
    )
    response = np.log(y_train) if scale == "ln(G8)" else y_train
    fitted.fit(train, response, cat_features=cat_features)
    prediction = fitted.predict(valid, thread_count=1)
    if scale == "ln(G8)":
        prediction = np.exp(prediction)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite wage prediction.")
    return prediction


def fit_task(job):
    fold, segment, scale, loss, settings, train, valid, wages, observed, cats, seed = job
    started = time.monotonic()
    pred = fit_predict(train, valid, wages, cats, seed, scale, loss, settings)
    mae = criterion(np.abs(pred - observed))
    return (fold, segment, scale, loss, settings), mae, pred, time.monotonic() - started


def features_for_split(builder, x_train, x_valid):
    preprocessor = builder()
    return preprocessor.fit_transform(x_train), preprocessor.transform(x_valid)


def execute_jobs(pool, jobs, stage):
    pending = [pool.submit(fit_task, job) for job in jobs]
    results = {}
    for i, future in enumerate(as_completed(pending), 1):
        key, mae, predicted, seconds = future.result()
        results[key] = (mae, predicted)
        print(f"{stage} {i}/{len(pending)} | fold {key[0]} {key[2]} {key[3]} | {seconds:.1f}s", flush=True)
    return results


def metrics(frame):
    errors = frame["prediction_rm"].to_numpy() - frame["actual_rm"].to_numpy()
    d10 = frame["wage_decile"].to_numpy() == 10
    return {
        "rows": len(frame), "d10_rows": int(d10.sum()),
        "mae_rm": criterion(np.abs(errors)),
        "rmse_rm": float(np.sqrt(np.mean(errors ** 2))),
        "mean_error_rm": criterion(errors),
        "d10_mae_rm": criterion(np.abs(errors[d10])),
    }


def predictions_frame(archive_folds, predictions, selection, wages, deciles):
    parts = []
    for fold, (_, held) in enumerate(archive_folds, 1):
        actual = wages.iloc[held]
        for scale in TARGETS:
            for loss in LOSSES:
                settings = selection[fold, scale, loss]
                _, predicted = predictions[fold, "outer", scale, loss, settings]
                parts.append(pd.DataFrame({
                    "fold": fold, "target": scale, "loss": loss, "source_row_id": actual.index,
                    "actual_rm": actual.to_numpy(), "prediction_rm": predicted,
                    "wage_decile": deciles.loc[actual.index].astype(int).to_numpy(),
                }))
    frame = pd.concat(parts, ignore_index=True)
    for _, arm in frame.groupby(["target", "loss"], sort=False):
        if len(arm) != len(wages) or set(arm["source_row_id"]) != set(wages.index):
            raise ValueError("The comparison has missing or repeated development rows.")
        if arm["wage_decile"].eq(10).sum() != 2194:
            raise ValueError("Unexpected D10 cohort.")
    return frame


def summarize(frame, stem):
    grouped = frame.groupby(["target", "loss"], sort=False)
    summary = pd.DataFrame([
        {"target": scale, "loss": loss, **metrics(part)}
        for (scale, loss), part in grouped
    ])
    fold_results = pd.DataFrame([
        {"fold": int(fold), "target": scale, "loss": loss, **metrics(part)}
        for (fold, scale, loss), part in frame.groupby(["fold", "target", "loss"], sort=False)
    ])
    save_csv(summary, OUT / f"{stem}_summary.csv")
    save_csv(fold_results, OUT / f"{stem}_fold_metrics.csv")
    save_csv(frame, OUT / f"{stem}_predictions.csv")
    return summary


def plot_summary(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Raw G8 · squared", "Raw G8 · absolute", "Log G8 · squared", "Log G8 · absolute"]
    colors = ["#6F858F", "#26766C"] * 2
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.85), layout="constrained")
    for i, (axis, metric, heading) in enumerate(zip(
        axes, ("mae_rm", "d10_mae_rm"), ("All development records", "Highest actual-wage decile")
    )):
        values = summary[metric].to_numpy()
        bars = axis.barh(labels if i == 0 else range(len(labels)), values, color=colors, height=0.56)
        if i:
            axis.set_yticks(range(len(labels)))
            axis.set_yticklabels([])
        axis.bar_label(bars, labels=[f"{v:,.2f}" for v in values], padding=4, fontsize=9)
        axis.set(title=heading, xlabel="Out-of-fold MAE (RM)", xlim=(0, 1.27 * values.max()))
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.24)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    fig.savefig(OUT / "loss_comparison.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(budget, workers):
    archive, _, protocol, week6, x, wages, outer, deciles, setup_hash, data_hash = setup()
    if len(x) != 21940 or len(outer) != 5:
        raise ValueError("The verified development split is required.")
    builder = week6["build_catboost_preprocessor"]
    cats = week6["CATBOOST_CATEGORICAL_FEATURES"]
    seed = protocol["search_seed"]
    inner = KFold(n_splits=protocol["inner_folds"], shuffle=True, random_state=protocol["inner_seed"])
    scores, fixed, slates, outer_mats, inner_mats = {}, {}, {}, {}, {}
    for fold, (train, valid) in enumerate(outer, 1):
        for scale in TARGETS:
            archived = inner_archives(archive, budget, fold, scale)
            scores[fold, scale] = archived
            setting = min(archived, key=lambda k: (criterion(archived[k]), k))
            for loss in LOSSES:
                fixed[fold, scale, loss] = setting
        raw, log = (scores[fold, scale] for scale in TARGETS)
        if set(raw) != set(log):
            raise ValueError("The raw and log archives do not share candidate settings.")
        slates[fold] = tuple(dict.fromkeys(fixed[fold, scale, "RMSE"] for scale in TARGETS))
        outer_mats[fold] = (*features_for_split(builder, x.iloc[train], x.iloc[valid]),
                            wages.iloc[train].to_numpy(), wages.iloc[valid].to_numpy())
        for split, (fit, check) in enumerate(inner.split(train)):
            a, b = train[fit], train[check]
            inner_mats[fold, split] = (
                *features_for_split(builder, x.iloc[a], x.iloc[b]),
                wages.iloc[a].to_numpy(), wages.iloc[b].to_numpy(),
            )

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "archived 48-candidate raw and log RMSE winners shared within each outer fold",
        "targets": TARGETS, "losses": LOSSES, "development_rows": len(x), "test_evaluated": False,
        "loader_setup_sha256": setup_hash, "development_sha256": data_hash,
        "archived_48_summary_sha256": digest(budget / "paired_oof.csv"),
        "per_fold_candidates": {str(f): [json.loads(k) for k in s] for f, s in slates.items()},
        "experiment_sha256": digest(Path(__file__)),
    }
    manifest_file = OUT / "run_inputs.json"
    manifest = json.loads(json.dumps(manifest))
    if manifest_file.exists() and read_json(manifest_file) != manifest:
        raise ValueError(f"Existing results use a different protocol: {OUT}")
    save_json(manifest, manifest_file)
    print("Matched all five archived outer folds and 21,940 development records.", flush=True)
    print("Shared candidate counts by fold:", [len(s) for s in slates.values()], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if (OUT / "fixed_predictions.csv").exists():
            cached = pd.read_csv(OUT / "fixed_predictions.csv")
            outer_scores = {}
            for (fold, scale, loss), block in cached.groupby(["fold", "target", "loss"]):
                valid_y = wages.iloc[outer[int(fold) - 1][1]]
                np.testing.assert_array_equal(block["source_row_id"], valid_y.index)
                np.testing.assert_allclose(block["actual_rm"], valid_y, rtol=0, atol=1e-8)
                key = (int(fold), "outer", scale, loss, fixed[int(fold), scale, loss])
                outer_scores[key] = (metrics(block)["mae_rm"], block["prediction_rm"].to_numpy())
            if len(outer_scores) != len(fixed):
                raise ValueError("Incomplete fixed-control checkpoint.")
        else:
            jobs = [
                (fold, "outer", scale, loss, fixed[fold, scale, loss], *outer_mats[fold], cats, seed)
                for fold in slates for scale in TARGETS for loss in LOSSES
            ]
            outer_scores = execute_jobs(pool, jobs, "Fixed controls")
            fixed_frame = predictions_frame(outer, outer_scores, fixed, wages, deciles)
            baseline = pd.read_csv(budget / "paired_oof.csv").set_index("source_row_id")
            comparison = fixed_frame.loc[
                fixed_frame["target"].eq("ln(G8)") & fixed_frame["loss"].eq("RMSE")
            ].set_index("source_row_id")
            np.testing.assert_allclose(
                comparison["prediction_rm"], baseline.loc[comparison.index, "Budget 48 Prediction"],
                rtol=0, atol=1e-7,
            )
            fixed_summary = summarize(fixed_frame, "fixed")
            print(fixed_summary.to_string(index=False), flush=True)

        jobs = [
            (fold, split, scale, "MAE", key, *inner_mats[fold, split], cats, seed)
            for fold, keys in slates.items() for key in keys
            for scale in TARGETS for split in range(protocol["inner_folds"])
        ]
        score_file = OUT / "inner_candidate_scores.csv"
        if score_file.exists():
            inner_rows = csv_rows(score_file)
        else:
            results = execute_jobs(pool, jobs, "Absolute-loss inner CV")
            inner_rows = []
            for fold, keys in slates.items():
                for scale in TARGETS:
                    for loss in LOSSES:
                        for key in keys:
                            split_scores = scores[fold, scale][key] if loss == "RMSE" else [
                                results[(fold, split, scale, loss, key)][0]
                                for split in range(protocol["inner_folds"])
                            ]
                            inner_rows.append({
                                "fold": fold, "target": scale, "loss": loss, "settings": key,
                                "inner_mae_rm": criterion(split_scores),
                                "inner_fold_mae_rm": json.dumps(split_scores),
                                "source": "archived 48-candidate search" if loss == "RMSE" else "new fit",
                            })
            save_csv(pd.DataFrame(inner_rows), score_file)

        group = pd.DataFrame(inner_rows)
        group["fold"] = group["fold"].astype(int)
        group["inner_mae_rm"] = group["inner_mae_rm"].astype(float)
        winner = group.sort_values(["inner_mae_rm", "settings"]).drop_duplicates(["fold", "target", "loss"])
        if len(winner) != len(fixed):
            raise ValueError("One or more outer configurations could not be selected.")
        choices = {(int(r.fold), r.target, r.loss): r.settings for r in winner.itertuples()}
        jobs = [
            (fold, "outer", scale, loss, settings, *outer_mats[fold], cats, seed)
            for (fold, scale, loss), settings in choices.items()
            if (fold, "outer", scale, loss, settings) not in outer_scores
        ]
        outer_scores.update(execute_jobs(pool, jobs, "Selected outer refits"))

    final_frame = predictions_frame(outer, outer_scores, choices, wages, deciles)
    summary = summarize(final_frame, "loss")
    save_csv(winner.sort_values(["fold", "target", "loss"]), OUT / "selected_parameters.csv")
    plot_summary(summary)
    save_json({
        **manifest, "arms": len(summary), "oof_predictions": len(final_frame),
        "new_absolute_loss_inner_fits": sum(len(s) for s in slates.values()) * len(TARGETS) * 3,
        "wage_decile_10_rows_per_arm": 2194,
    }, OUT / "completed.json")
    print("\nCompleted. The four arms use identical outer development rows.")
    print(summary.to_string(index=False))
    print("Outputs:", OUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    run(args.budget_archive, args.workers)

