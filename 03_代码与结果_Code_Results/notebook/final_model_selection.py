"""Select and fit the final F0 CatBoost model on the development set."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

import week8_catboost_loss_experiment as week8
from week9_error_diagnostics import error_metrics, load_evaluation_rows


OUT = week8.PROJECT / "results/final_model_selection/v1"
CACHE = OUT / "_fit_cache"
ARMS = tuple(product(week8.TARGETS, week8.LOSSES))
BUDGET = 10


def parameter_order(keys):
    """Represent each archived depth by a central and a spread-out pair of settings."""
    keys = sorted(keys)
    settings = [json.loads(k) for k in keys]
    values = np.array([[p["iterations"], np.log(p["learning_rate"]), np.log(p["l2_leaf_reg"])]
                       for p in settings])
    values = (values - values.min(axis=0)) / np.ptp(values, axis=0)
    core, reserve = [], []
    for depth in sorted({p["depth"] for p in settings}):
        rows = np.flatnonzero([p["depth"] == depth for p in settings])
        points = values[rows]
        distance = np.square(points[:, None, :] - points[None, :, :]).sum(axis=2)
        centre = int(distance.sum(axis=1).argmin())
        distant = int(distance[centre].argmax())
        extra = int(distance[:, [centre, distant]].min(axis=1).argmax())
        core.extend(keys[rows[i]] for i in (centre, distant))
        reserve.append(keys[rows[extra]])
    return core + reserve


def archived_inputs(archive, folds, setup_hash, data_hash):
    squared = {(fold, target): week8.inner_archives(archive, week8.DEFAULT_ARCHIVE, fold, target)
               for fold in range(1, folds + 1) for target in week8.TARGETS}
    keys = set(squared[1, week8.TARGETS[0]])
    if any(set(scores) != keys for scores in squared.values()):
        raise ValueError("The archived searches do not share the same 48 combinations.")
    previous = week8.read_json(week8.OUT / "completed.json")
    if (previous["loader_setup_sha256"], previous["development_sha256"]) != (setup_hash, data_hash):
        raise ValueError("Week 8 was run on a different dataset or development split.")
    common = parameter_order(keys)
    slates = {}
    for fold in range(1, folds + 1):
        # These controls came only from this outer fold's training-side searches.
        controls = [week8.settings_key(json.dumps(p)) for p in previous["per_fold_candidates"][str(fold)]]
        expected = {
            min(squared[fold, t], key=lambda k: (week8.criterion(squared[fold, t][k]), k))
            for t in week8.TARGETS
        }
        if set(controls) != expected:
            raise ValueError(f"The training-side controls for fold {fold} differ from Week 8.")
        slates[fold] = list(dict.fromkeys(controls + common))[:BUDGET]
        if len(slates[fold]) != BUDGET:
            raise ValueError(f"Fold {fold} has an incomplete shared candidate list.")
    absolute = {}
    for row in week8.csv_rows(week8.OUT / "inner_candidate_scores.csv"):
        if row["loss"] == "MAE":
            absolute[int(row["fold"]), row["target"], week8.settings_key(row["settings"])] = (
                json.loads(row["inner_fold_mae_rm"])
            )
    return slates, squared, absolute


def prepare_inner(features, wages, outer_train, builder, splitter):
    block = []
    for train, valid in splitter.split(outer_train):
        a, b = outer_train[train], outer_train[valid]
        x_train, x_valid = week8.features_for_split(builder, features.iloc[a], features.iloc[b])
        block.append((x_train, x_valid, wages.iloc[a].to_numpy(), wages.iloc[b].to_numpy()))
    return block


def inner_fit(block, cats, seed, target, loss, settings):
    return [
        week8.criterion(np.abs(week8.fit_predict(x, v, y, cats, seed, target, loss, settings) - observed))
        for x, v, y, observed in block
    ]


def collect_inner(jobs, prior, workers, checkpoint, phase):
    cached = week8.read_json(checkpoint) if checkpoint.exists() else {}
    pending = {key: args for key, args in jobs.items() if key not in cached}
    print(f"{phase}: {len(prior)} archived, {len(cached)} cached, {len(pending)} candidate jobs to fit.",
          flush=True)
    if pending:
        # Queue deeper, longer fits first to reduce the time spent waiting on the last worker.
        def approximate_cost(item):
            settings = json.loads(item[1][-1])
            return settings["iterations"] * (2 ** settings["depth"])

        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(inner_fit, *args): key for key, args in
                     sorted(pending.items(), key=approximate_cost, reverse=True)}
            for completed, task in enumerate(as_completed(tasks), 1):
                cached[tasks[task]] = task.result()
                week8.save_json(cached, checkpoint)
                if completed == len(tasks) or completed % 8 == 0:
                    print(f"{phase}: {completed}/{len(tasks)} new candidate jobs complete.", flush=True)
    return {**prior, **{key: (cached[key], "CatBoost refit") for key in jobs}}


def result_row(fold, target, loss, candidate, settings, scores, origin):
    if len(scores) != 3 or not np.isfinite(scores).all() or min(scores) < 0:
        raise ValueError("Incomplete inner-fold MAE scores.")
    return {"fold": fold, "target": target, "loss": loss, "candidate": candidate,
            **json.loads(settings), "settings": settings, "mean_inner_mae_rm": week8.criterion(scores),
            **{f"inner_{k}_mae_rm": float(s) for k, s in enumerate(scores, 1)}, "source": origin}


def new_model(train, wages, cats, seed, target, loss, settings):
    fitted = CatBoostRegressor(**json.loads(settings), loss_function=loss, random_seed=seed,
                               thread_count=1, verbose=False, allow_writing_files=False)
    response = np.log(wages) if target == "ln(G8)" else wages
    fitted.fit(train, response, cat_features=cats)
    return fitted


def in_ringgit(prediction, target):
    return np.exp(prediction) if target == "ln(G8)" else prediction


def save_model(fitted, path):
    draft = path.with_suffix(".tmp.cbm")
    fitted.save_model(str(draft))
    draft.replace(path)


def outer_fit(train, valid, wages, cats, seed, target, loss, settings, model_path, score_path):
    if model_path.is_file() and score_path.is_file():
        with np.load(score_path) as cached:
            if cached["settings"].item() == settings:
                np.testing.assert_array_equal(cached["ids"], valid.index)
                return cached["prediction_rm"]
    fitted = new_model(train, wages, cats, seed, target, loss, settings)
    prediction = in_ringgit(fitted.predict(valid, thread_count=1), target)
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite outer-fold predictions.")
    save_model(fitted, model_path)
    draft = score_path.with_suffix(".tmp.npz")
    np.savez_compressed(draft, ids=valid.index.to_numpy(), prediction_rm=prediction, settings=settings)
    draft.replace(score_path)
    return prediction


def score_block(block):
    actual = block["actual_rm"]
    pred = block["prediction_rm"]
    err = pred - actual
    tail = block["wage_decile"].eq(10)
    weight = block["weight"]
    return {
        "rows": len(block), **error_metrics(err), "r2": float(r2_score(actual, pred)),
        **{f"weighted_{k}": v for k, v in error_metrics(err, weight).items()},
        "weighted_r2": float(r2_score(actual, pred, sample_weight=weight)),
        "d10_rows": int(tail.sum()), "d10_mae_rm": float(err[tail].abs().mean()),
        "d10_mean_error_rm": float(err[tail].mean()),
        "d10_weighted_mae_rm": float(np.average(err[tail].abs(), weights=weight[tail])),
        "d10_severe_underprediction_pct": float(100 * pred[tail].le(0.70 * actual[tail]).mean()),
    }


def winning_shap_part(model_path, valid, cats, target, prediction):
    model = CatBoostRegressor().load_model(str(model_path))
    pool = Pool(valid, cat_features=cats, thread_count=1)
    native = model.predict(pool, thread_count=1)
    np.testing.assert_allclose(in_ringgit(native, target), prediction, rtol=0, atol=1e-7)
    values = model.get_feature_importance(pool, type="ShapValues", shap_calc_type="Regular",
                                          thread_count=1)
    np.testing.assert_allclose(values.sum(axis=1), native, rtol=5e-10, atol=1e-8)
    return values[:, :-1]


def explain_winner(arm, fold_indices, features, deciles, matrices, models, predictions, cats, workers):
    target, _ = arm
    contributions = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(winning_shap_part, models[fold, *arm], matrices[fold][1], cats, target,
                        predictions[fold, *arm]): fold
            for fold in range(1, len(fold_indices) + 1)
        }
        for task in as_completed(tasks):
            fold = tasks[task]
            ids = features.index[fold_indices[fold - 1][1]]
            contributions.append(pd.DataFrame(task.result(), index=ids, columns=features.columns))
            print(f"Selected-model SHAP: fold {fold} complete.", flush=True)
    phi = pd.concat(contributions)
    if not phi.index.is_unique or set(phi.index) != set(features.index):
        raise ValueError("Selected-model SHAP must cover the development validation rows once.")
    tables = []
    for cohort, rows in (("All", phi), ("D10", phi.loc[deciles.loc[phi.index].eq(10)])):
        absolute = rows.abs().mean().sort_values(ascending=False)
        tables.append(pd.DataFrame({
            "cohort": cohort, "rows": len(rows), "rank": np.arange(1, len(absolute) + 1),
            "feature": absolute.index, "mean_abs_shap": absolute.to_numpy(),
            "importance_pct": (100 * absolute / absolute.sum()).to_numpy(),
            "unit": "log points" if target == "ln(G8)" else "RM",
        }))
    week8.save_csv(pd.concat(tables, ignore_index=True), OUT / "selected_oof_shap.csv")


def run(workers):
    archive, _, protocol, week6, features, wages, folds, deciles, setup_hash, data_hash = week8.setup()
    if len(features) != 21940 or len(folds) != 5 or protocol["inner_folds"] != 3:
        raise ValueError("Expected the original development set and the five-by-three design.")
    slates, squared, absolute = archived_inputs(archive, len(folds), setup_hash, data_hash)
    final_settings = sorted(set().union(*slates.values()))
    cats = week6["CATBOOST_CATEGORICAL_FEATURES"]
    build = week6["build_catboost_preprocessor"]
    seed = protocol["search_seed"]
    split = KFold(n_splits=3, shuffle=True, random_state=protocol["inner_seed"])
    manifest = {
        "development_rows": len(features), "outer_folds": 5, "inner_folds": 3,
        "features": features.columns.tolist(), "categorical_features": cats,
        "outer_seed": protocol["outer_seed"], "inner_seed": protocol["inner_seed"], "fit_seed": seed,
        "selection_rule": "Lowest pooled equal-weight out-of-fold MAE in ringgit among the four arms.",
        "tie_rule": "Use the fixed target/loss order and the recorded candidate order for exact ties.",
        "arms": [list(arm) for arm in ARMS], "holdout_evaluated": False,
        "shared_candidates_per_outer_fold": BUDGET,
        "candidates_by_fold": {str(f): [json.loads(k) for k in keys] for f, keys in slates.items()},
        "final_candidates": [json.loads(k) for k in final_settings],
        "development_sha256": data_hash, "setup_sha256": setup_hash,
        "catboost_version": catboost.__version__, "runner_sha256": week8.digest(Path(__file__)),
        "earlier_comparison_sha256": week8.digest(week8.OUT / "inner_candidate_scores.csv"),
    }
    path = OUT / "selection_protocol.json"
    if path.exists() and week8.read_json(path) != manifest:
        raise ValueError("The existing final-selection results use a different protocol.")
    week8.save_json(manifest, path)

    jobs, recorded, tags = {}, {}, {}
    for fold, (train, _) in enumerate(folds, 1):
        matrices = prepare_inner(features, wages, train, build, split)
        for candidate, settings in enumerate(slates[fold], 1):
            for arm_id, (target, loss) in enumerate(ARMS, 1):
                key = f"{fold}-{arm_id}-{candidate}"
                tags[key] = (fold, target, loss, candidate, settings)
                if loss == "RMSE":
                    recorded[key] = (squared[fold, target][settings], "Week 6/8 squared archive")
                elif (fold, target, settings) in absolute:
                    recorded[key] = (absolute[fold, target, settings], "Week 8 absolute archive")
                else:
                    jobs[key] = (matrices, cats, seed, target, loss, settings)
    scored = collect_inner(jobs, recorded, workers, CACHE / "inner.json", "Nested comparison")
    inner = pd.DataFrame([result_row(*tag, *scored[key]) for key, tag in tags.items()])
    week8.save_csv(inner, OUT / "nested_candidate_scores.csv")
    selected = inner.sort_values(["mean_inner_mae_rm", "candidate"], kind="stable").drop_duplicates(
        ["fold", "target", "loss"]).sort_values(["fold", "target", "loss"])
    week8.save_csv(selected, OUT / "fold_settings.csv")

    evaluation, _, evaluation_setup, evaluation_data = load_evaluation_rows()
    if (evaluation_setup, evaluation_data) != (setup_hash, data_hash):
        raise ValueError("The evaluation weights belong to a different development set.")
    models, predictions, outer_matrices = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {}
        for fold, (train, valid) in enumerate(folds, 1):
            matrices = week8.features_for_split(build, features.iloc[train], features.iloc[valid])
            outer_matrices[fold] = matrices
            for arm_id, (target, loss) in enumerate(ARMS, 1):
                key = (fold, target, loss)
                settings = selected.loc[
                    selected["fold"].eq(fold) & selected["target"].eq(target) & selected["loss"].eq(loss),
                    "settings",
                ].item()
                model = CACHE / f"fold_{fold}_arm_{arm_id}.cbm"
                models[key] = model
                tasks[pool.submit(outer_fit, *matrices, wages.iloc[train].to_numpy(), cats, seed,
                                  target, loss, settings, model, model.with_suffix(".npz"))] = key
        for done, task in enumerate(as_completed(tasks), 1):
            predictions[tasks[task]] = task.result()
            if done == len(tasks) or done % 4 == 0:
                print(f"Outer validation: {done}/{len(tasks)} folds by configuration evaluated.", flush=True)
    params = {(r.fold, r.target, r.loss): r.settings for r in selected.itertuples()}
    oof = week8.predictions_frame(folds, {
        (fold, "outer", target, loss, params[fold, target, loss]): (None, pred)
        for (fold, target, loss), pred in predictions.items()
    }, params, wages, deciles).join(evaluation["weight"], on="source_row_id", validate="many_to_one")
    if oof["weight"].isna().any():
        raise ValueError("Every outer prediction needs its aligned survey weight.")
    week8.save_csv(oof, OUT / "outer_predictions.csv")
    by_fold = pd.DataFrame([
        {"fold": fold, "target": target, "loss": loss, **score_block(block)}
        for (fold, target, loss), block in oof.groupby(["fold", "target", "loss"])
    ])
    week8.save_csv(by_fold, OUT / "fold_metrics.csv")
    results = pd.DataFrame([
        {"target": target, "loss": loss, **score_block(oof.loc[oof["target"].eq(target) & oof["loss"].eq(loss)])}
        for target, loss in ARMS
    ]).sort_values("mae_rm", kind="stable").reset_index(drop=True)
    week8.save_csv(results, OUT / "model_comparison.csv")
    top = results.iloc[0]
    arm = (top["target"], top["loss"])
    print(f"Selected {arm[0]} / {arm[1]} at RM {top['mae_rm']:.4f} pooled OOF MAE.", flush=True)

    full_idx = np.arange(len(features))
    blocks = prepare_inner(features, wages, full_idx, build, split)
    jobs = {str(i): (blocks, cats, seed, *arm, key) for i, key in enumerate(final_settings, 1)}
    scored = collect_inner(jobs, {}, workers, CACHE / "final.json", "Full development parameter choice")
    final_cv = pd.DataFrame([
        result_row("full development", *arm, i, settings, *scored[str(i)])
        for i, settings in enumerate(final_settings, 1)
    ]).sort_values(["mean_inner_mae_rm", "candidate"], kind="stable")
    week8.save_csv(final_cv, OUT / "final_parameter_search.csv")
    winner = final_cv.iloc[0]
    model_path = OUT / "final_catboost.cbm"
    transformed = build().fit_transform(features)
    fitted = new_model(transformed, wages.to_numpy(), cats, seed, *arm, winner["settings"])
    save_model(fitted, model_path)
    loaded = CatBoostRegressor().load_model(str(model_path))
    np.testing.assert_array_equal(loaded.predict(transformed.iloc[:32], thread_count=1),
                                  fitted.predict(transformed.iloc[:32], thread_count=1))
    meta = {
        "model": "CatBoost", "target": arm[0], "training_loss": arm[1],
        "target_column": protocol["target"], "prediction_back_transform": "exp" if arm[0] == "ln(G8)" else "identity",
        "settings": json.loads(winner["settings"]), "training_rows": len(features),
        "final_parameter_selection_inner_mae_rm": float(winner["mean_inner_mae_rm"]),
        "selected_arm_development_oof_mae_rm": float(top["mae_rm"]),
        "development_p90_rm": float(wages.quantile(.90)),
        "holdout_evaluated": False, "holdout_rows_in_original_partition": 5485,
        "protocol_sha256": week8.digest(path), "model_sha256": week8.digest(model_path),
    }
    week8.save_json(meta, OUT / "final_model.json")
    explain_winner(arm, folds, features, deciles, outer_matrices, models, predictions, cats, workers)
    print(f"Final model and matched development-only results saved to {OUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.workers)
