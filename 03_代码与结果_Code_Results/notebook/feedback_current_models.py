"""Complete the feedback checks using the latest development-fold predictions."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import r2_score

import final_model_selection as final
import week8_catboost_loss_experiment as week8
import week9_error_diagnostics as diagnostics
import week9_shap_analysis as comparison
import week9_shap_replay as replay


OUT = week8.PROJECT / "results/supervisor_feedback_review/v1"
SPLITS = ("Original folds", "Exact records grouped")
TARGETS = ("Original G8", "ln(G8)")


def refresh_profiles(evaluation, predictions):
    actual = evaluation["actual_rm"]
    scores = []
    for name in predictions:
        prediction = predictions[name]
        error = prediction - actual
        scores.append({
            "configuration": name, "rows": len(actual),
            **diagnostics.error_metrics(error), "r2": r2_score(actual, prediction),
            **{f"weighted_{k}": v for k, v in diagnostics.error_metrics(error, evaluation["weight"]).items()},
            "weighted_r2": r2_score(actual, prediction, sample_weight=evaluation["weight"]),
        })
    week8.save_csv(pd.DataFrame(scores).sort_values("mae_rm"), OUT / "current_weighted_scores.csv")
    decile = diagnostics.error_profile(evaluation, predictions, "decile")
    diagnostics.check_rollup(decile, evaluation, predictions)
    week8.save_csv(decile, OUT / "current_decile_errors.csv")
    subgroups = []
    for dimension in diagnostics.DIMENSIONS:
        group = diagnostics.error_profile(evaluation, predictions, dimension)
        diagnostics.check_rollup(group, evaluation, predictions)
        subgroups.append(group.rename(columns={dimension: "group"}).assign(dimension=dimension))
    week8.save_csv(pd.concat(subgroups, ignore_index=True), OUT / "current_subgroup_errors.csv")

    d10 = evaluation.loc[evaluation["decile"].eq(10)]
    groups = ["Industry", "Occupation"]
    table = []
    for name in predictions:
        error = predictions.loc[d10.index, name] - d10["actual_rm"]
        block = d10[groups + ["weight"]].assign(
            severe=error.le(-0.3 * d10["actual_rm"]), abs_error=error.abs(), signed_error=error,
        )
        groups_with_error = block.groupby(groups)
        counts = groups_with_error.agg(
            rows=("severe", "size"), severe_rows=("severe", "sum"),
            mae_rm=("abs_error", "mean"), mean_error_rm=("signed_error", "mean"),
        )
        masses = (block["weight"] * block["severe"]).groupby([block[g] for g in groups]).sum()
        counts["severe_pct"] = 100 * counts["severe_rows"] / counts["rows"]
        counts["weighted_severe_pct"] = 100 * masses / groups_with_error["weight"].sum()
        if counts["rows"].sum() != 2194 or counts["severe_rows"].sum() != block["severe"].sum():
            raise ValueError("The industry and occupation tables must cover every D10 record.")
        table.append(counts.reset_index().assign(configuration=name))
    week8.save_csv(pd.concat(table, ignore_index=True), OUT / "current_d10_industry_occupation.csv")


def exact_record_folds(source, features, folds, wages, target_column):
    ids = set(features.index)
    raw = pd.read_csv(source, skiprows=lambda row: row > 0 and row - 1 not in ids,
                      float_precision="round_trip")
    raw.index = sorted(ids)
    raw = raw.loc[features.index]
    np.testing.assert_allclose(raw[target_column], wages, atol=1e-9, rtol=0)
    groups = raw.groupby(list(raw.columns), sort=False, dropna=False).ngroup().to_numpy()
    original = np.zeros(len(features), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        original[validation] = fold
    membership = pd.crosstab(groups, original)
    grouped = membership.idxmax(axis=1).loc[groups].to_numpy()
    if pd.DataFrame({"group": groups, "fold": grouped}).groupby("group")["fold"].nunique().max() != 1:
        raise ValueError("An exact-record group is split across grouped folds.")
    return original, grouped, groups


def grouped_validation(source, protocol, week6, features, wages, folds, deciles, locked, workers):
    original, grouped, exact = exact_record_folds(source, features, folds, wages, protocol["target"])
    records, ordinary_matches = [], np.zeros(len(features), dtype=bool)
    builder, cats = week6["build_catboost_preprocessor"], week6["CATBOOST_CATEGORICAL_FEATURES"]
    params = json.dumps(locked["settings"], sort_keys=True)
    predictions = {(scheme, target): np.full(len(features), np.nan)
                   for scheme in SPLITS for target in TARGETS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {}
        for scheme, assignments in zip(SPLITS, (original, grouped)):
            for fold in range(1, len(folds) + 1):
                valid = np.flatnonzero(assignments == fold)
                train = np.flatnonzero(assignments != fold)
                matches = np.isin(exact[valid], exact[train])
                if scheme == SPLITS[0]:
                    ordinary_matches[valid] = matches
                records.append({"scheme": scheme, "fold": fold, "validation_rows": len(valid),
                                "exact_matches_in_training": int(matches.sum()),
                                "reassigned_validation_rows": int((original[valid] != assignments[valid]).sum())})
                x, v = week8.features_for_split(builder, features.iloc[train], features.iloc[valid])
                for target in TARGETS:
                    task = pool.submit(week8.fit_predict, x, v, wages.iloc[train].to_numpy(), cats,
                                       protocol["search_seed"], target, "MAE", params)
                    tasks[task] = (scheme, target, valid)
        for done, task in enumerate(as_completed(tasks), 1):
            scheme, target, valid = tasks[task]
            predictions[scheme, target][valid] = task.result()
            if done == len(tasks) or done % 5 == 0:
                print(f"Exact-record sensitivity: {done}/{len(tasks)} fixed-setting fits", flush=True)
    matches = pd.DataFrame(records)
    if ordinary_matches.sum() != 237 or matches.loc[
        matches["scheme"].eq(SPLITS[1]), "exact_matches_in_training"
    ].sum():
        raise ValueError("The original or grouped split disagrees with the Week 7 matches.")
    week8.save_csv(matches, OUT / "current_exact_record_folds.csv")
    records = []
    for key, pred in predictions.items():
        if not np.isfinite(pred).all():
            raise ValueError("A fixed-setting comparison has missing predictions.")
        residual = pred - wages.to_numpy()
        for group, mask in (
            ("All", np.ones(len(wages), dtype=bool)), ("D10", deciles.loc[wages.index].eq(10)),
            ("Ordinary validation records with a match", ordinary_matches),
        ):
            records.append({
                "scheme": key[0], "target": key[1], "cohort": group, "rows": int(mask.sum()),
                **diagnostics.error_metrics(residual[mask]),
            })
    week8.save_csv(pd.DataFrame(records), OUT / "current_duplicate_sensitivity.csv")


def predict_changed_log_coalitions(model_path, case, panel, reference):
    model = CatBoostRegressor().load_model(str(model_path))
    columns = case["valid"].columns.tolist()
    categorical = [columns.index(name) for name in case["categorical"]]
    masks = ((np.arange(1 << len(columns))[:, None] >> np.arange(len(columns))) & 1).astype(bool)
    validation = case["valid"].iloc[panel].to_numpy(dtype=object)
    background = case["train"].iloc[reference].to_numpy(dtype=object)
    rm, log = (np.empty((len(panel), len(masks))) for _ in range(2))
    for start in range(0, len(panel), comparison.PREDICTION_BATCH):
        stop = min(start + comparison.PREDICTION_BATCH, len(panel))
        hybrids = np.where(masks[None, :, None, :],
                           validation[start:stop, None, None, :], background[None, None, :, :])
        pool = Pool(hybrids.reshape(-1, len(columns)), cat_features=categorical,
                    feature_names=columns, thread_count=1)
        predicted = model.predict(pool, thread_count=1).reshape(stop - start, len(masks), len(reference))
        rm[start:stop] = np.exp(predicted).mean(axis=2)
        log[start:stop] = predicted.mean(axis=2)
    return rm, log


def refresh_interactions(evaluation, predictions):
    protocol, _, cases = replay.load_inputs()
    earlier = pd.read_csv(week8.OUT / "selected_parameters.csv")
    chosen = pd.read_csv(final.OUT / "fold_settings.csv")
    match = chosen.loc[chosen["loss"].eq("MAE")].merge(
        earlier.loc[earlier["loss"].eq("MAE")], on=["fold", "target"], suffixes=("_current", "_old"),
        validate="one_to_one",
    )
    changed = match.loc[match["settings_current"].map(json.loads).ne(match["settings_old"].map(json.loads))]
    if changed["target"].eq("Original G8").any():
        raise ValueError("The original-wage panel needs to be replayed for its changed settings.")
    changed_folds = set(changed["fold"])
    example = comparison.historical_example()
    reference_features = pd.read_csv(
        replay.OUT / "global_native_importance.csv"
    ).query('cohort == "All" and target == "ln(G8)"').nsmallest(4, "rank")["feature"].to_list()
    pairs = list(combinations(reference_features, 2))
    features = protocol["features"]
    pair_indices = [(features.index(a), features.index(b)) for a, b in pairs]
    panel_rows, pair_rows = [], []
    for case in cases:
        fold = case["fold"]
        if case["model"] != "raw":
            continue
        panel, sampled, ref, refs = comparison.make_panel(case, example)
        with np.load(comparison.coalition_path(fold)) as stored:
            np.testing.assert_array_equal(stored["ids"], case["ids"][panel])
            np.testing.assert_array_equal(stored["sampled"], sampled)
            np.testing.assert_array_equal(stored["reference_ids"], refs)
            raw, log, native = (stored[f].copy() for f in comparison.FUNCTIONS)
        if fold in changed_folds:
            arm_id = final.ARMS.index(("ln(G8)", "MAE")) + 1
            log, native = predict_changed_log_coalitions(
                final.CACHE / f"fold_{fold}_arm_{arm_id}.cbm", case, panel, ref
            )
            print(f"Common-reference SHAP: refreshed log predictions in fold {fold}", flush=True)
        ids = case["ids"][panel]
        for target, unit, values in (
            ("Original G8", "RM", raw), ("ln(G8)", "RM", log), ("ln(G8)", "log points", native),
        ):
            if unit == "RM":
                expected = predictions.loc[ids, diagnostics.FITS["CatBoost", target, "MAE"]]
                np.testing.assert_allclose(values[:, -1], expected, atol=1e-7, rtol=0)
            phi, interaction = comparison.effects(values[sampled], len(features), pair_indices)
            d10 = evaluation.loc[ids[sampled], "decile"].eq(10).to_numpy()
            panel_rows.append(pd.DataFrame(phi, columns=features).assign(target=target, unit=unit, d10=d10))
            pair_rows.append(pd.DataFrame(interaction, columns=[" × ".join(p) for p in pairs]).assign(
                target=target, unit=unit, d10=d10,
            ))
    panel = pd.concat(panel_rows)
    interactions = pd.concat(pair_rows)
    importance, joint = [], []
    for (target, unit), block in panel.groupby(["target", "unit"], sort=False):
        for group, mask in (("All", block["d10"].notna()), ("D10", block["d10"])):
            rows = block.loc[mask, features]
            if len(rows) != (600 if group == "All" else 60):
                raise ValueError("The current estimates must use the original SHAP validation panel.")
            absolute = rows.abs().mean()
            importance.extend(
                {"cohort": group, "target": target, "unit": unit, "rows": len(rows), "feature": feature,
                 "mean_abs_shap": value, "importance_pct": 100 * value / absolute.sum()}
                for feature, value in absolute.sort_values(ascending=False).items()
            )
            other = interactions.loc[interactions["target"].eq(target) & interactions["unit"].eq(unit)]
            if group == "D10":
                other = other.loc[other["d10"]]
            for a, b in pairs:
                name = f"{a} × {b}"
                absolute_pair = other[name].abs().mean()
                joint.append({"cohort": group, "target": target, "unit": unit, "rows": len(rows),
                              "pair": name, "mean_abs_interaction": absolute_pair,
                              "mean_signed_interaction": other[name].mean(),
                              "relative_to_feature_importance_pct": 100 * absolute_pair / absolute.sum()})
    week8.save_csv(pd.DataFrame(importance), OUT / "current_common_reference_shap.csv")
    week8.save_csv(pd.DataFrame(joint).sort_values(
        ["cohort", "target", "unit", "mean_abs_interaction"], ascending=[True, True, True, False]
    ), OUT / "current_pair_interactions.csv")
    return sorted(changed_folds)


def run(workers):
    _, source, protocol, week6, features, wages, folds, deciles, setup_hash, data_hash = week8.setup()
    evaluated, _, checked_setup, checked_data = diagnostics.load_evaluation_rows()
    frozen_path = final.OUT / "final_model.json"
    frozen = week8.read_json(frozen_path)
    selection = week8.read_json(final.OUT / "selection_protocol.json")
    if ((setup_hash, data_hash) != (checked_setup, checked_data)
            or (setup_hash, data_hash) != (selection["setup_sha256"], selection["development_sha256"])):
        raise ValueError("All reviewed predictions must use the same development records.")
    if (frozen["target"], frozen["training_loss"]) != ("ln(G8)", "MAE"):
        raise ValueError("This review expects the currently selected log absolute-loss model.")
    latest = pd.read_csv(final.OUT / "outer_predictions.csv", float_precision="round_trip")
    latest = latest.rename(columns={"wage_decile": "decile"})
    predictions = diagnostics.load_candidate_predictions(evaluated)
    for (target, loss), block in latest.groupby(["target", "loss"]):
        name = diagnostics.FITS["CatBoost", target, loss]
        predictions[name] = diagnostics.align_prediction(block, evaluated, name)
    refresh_profiles(evaluated, predictions)
    changed_folds = refresh_interactions(evaluated, predictions)
    grouped_validation(source, protocol, week6, features, wages, folds, deciles, frozen, workers)
    week8.save_json({
        "development_rows": len(features), "holdout_evaluated": False,
        "configuration_hash": week8.digest(frozen_path), "development_sha256": data_hash,
        "predictive_comparison": list(predictions.columns),
        "duplicate_sensitivity": "Fixed final CatBoost settings for both targets and both split rules.",
        "duplicate_fixed_settings": frozen["settings"], "updated_shap_folds": changed_folds,
    }, OUT / "current_review_protocol.json")
    print("Updated group errors, pair interactions and exact-record sensitivity are complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".current_review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.workers)
