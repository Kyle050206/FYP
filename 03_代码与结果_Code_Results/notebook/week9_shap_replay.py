"""Recreate the archived CatBoost absolute-loss fits for development-fold SHAP."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import week8_catboost_loss_experiment as week8


OUT = week8.PROJECT / "results/week9/shap_analysis/v1"
FOLDS = OUT / "_fold_cache"
WEIGHTED = week8.PROJECT / "results/week9/weighted_evaluation/v1/weighted_evaluation.csv"
MODELS = {"raw": "Original G8", "log": "ln(G8)"}


def load_inputs():
    _, _, protocol, week6, features, wages, splits, deciles, setup_hash, data_hash = week8.setup()
    selected_path = week8.OUT / "selected_parameters.csv"
    prediction_path = week8.OUT / "loss_predictions.csv"
    selected = pd.read_csv(selected_path).loc[lambda df: df["loss"].eq("MAE")]
    selected = selected.set_index(["fold", "target"], verify_integrity=True)["settings"]
    if len(selected) != len(splits) * len(MODELS):
        raise ValueError("The archived two-scale absolute-loss comparison is incomplete.")
    settings = {
        str(fold): {model: json.loads(week8.settings_key(selected.loc[fold, target]))
                    for model, target in MODELS.items()}
        for fold in range(1, len(splits) + 1)
    }
    if any(arms["raw"] != arms["log"] for arms in settings.values()):
        raise ValueError("The archived pair no longer shares settings within every fold.")
    weighted = pd.read_csv(WEIGHTED).sort_values("mae_rm", kind="stable")
    primary = weighted.iloc[0]
    if tuple(primary[["model", "target", "training_loss"]]) != ("CatBoost", MODELS["log"], "Absolute"):
        raise ValueError("The archived equal-weight MAE leader has changed.")
    manifest = {
        "analysis": "Week 9 development-fold SHAP",
        "selection_rule": "Lowest pooled equal-weight RM MAE among the five archived candidates.",
        "selected_configuration": "CatBoost, ln(G8), Absolute, direct exp to RM, F0",
        "paired_configuration": "CatBoost, Original G8, Absolute, F0",
        "primary_mae_rm": float(primary["mae_rm"]),
        "development_rows": len(features),
        "folds": len(splits),
        "week9_holdout_evaluated": False,
        "features": features.columns.tolist(),
        "settings_by_fold": settings,
        "catboost_version": catboost.__version__,
        "fit_seed": protocol["search_seed"],
        "development_sha256": data_hash,
        "fold_setup_sha256": setup_hash,
        "archived_settings_sha256": week8.digest(selected_path),
        "archived_predictions_sha256": week8.digest(prediction_path),
        "archived_selection_sha256": week8.digest(WEIGHTED),
        "replay_code_sha256": week8.digest(Path(__file__)),
    }
    archived = pd.read_csv(prediction_path, float_precision="round_trip")
    archived = archived.loc[archived["loss"].eq("MAE")].set_index(
        ["fold", "target", "source_row_id"], verify_integrity=True
    ).sort_index()
    if len(archived) != len(features) * len(MODELS):
        raise ValueError("The archived absolute-loss predictions are incomplete.")
    build = week6["build_catboost_preprocessor"]
    cases = []
    categorical = week6["CATBOOST_CATEGORICAL_FEATURES"]
    for fold, (train, valid) in enumerate(splits, 1):
        observed = wages.iloc[valid]
        decile = deciles.loc[observed.index].to_numpy(dtype=int)
        preprocessor = build()
        x_train = preprocessor.fit_transform(features.iloc[train])
        x_valid = preprocessor.transform(features.iloc[valid])
        if x_valid.columns.tolist() != manifest["features"]:
            raise ValueError("The model feature order differs from the F0 table.")
        for model, target in MODELS.items():
            block = archived.loc[(fold, target)].reindex(observed.index)
            np.testing.assert_allclose(block["actual_rm"], observed, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(block["wage_decile"], decile)
            archived_prediction = block["prediction_rm"].to_numpy()
            if not np.isfinite(archived_prediction).all():
                raise ValueError("The archived fold prediction is missing or nonfinite.")
            cases.append({
                "fold": fold, "model": model, "settings": settings[str(fold)][model],
                "seed": protocol["search_seed"], "categorical": categorical,
                "train": x_train, "valid": x_valid, "train_wages": wages.iloc[train].to_numpy(),
                "actual": observed.to_numpy(), "ids": observed.index.to_numpy(),
                "decile": decile, "archived_prediction": archived_prediction,
            })
    return manifest, features, cases


def cache_paths(fold, model):
    stem = FOLDS / f"fold_{fold:02d}_{model}"
    return stem.with_suffix(".cbm"), stem.with_suffix(".npz")


def check_result(result, case):
    np.testing.assert_array_equal(result["ids"], case["ids"])
    np.testing.assert_array_equal(result["decile"], case["decile"])
    phi = result["phi"]
    if phi.shape != (len(case["ids"]), case["valid"].shape[1]) or not np.isfinite(phi).all():
        raise ValueError("Invalid native SHAP matrix.")
    native = result["native"]
    reconstructed = phi.sum(axis=1) + result["base"]
    np.testing.assert_allclose(reconstructed, native, rtol=5e-10, atol=1e-8)
    prediction_rm = np.exp(native) if case["model"] == "log" else native
    np.testing.assert_allclose(prediction_rm, case["archived_prediction"], rtol=0, atol=1e-7)
    return {
        "fold": case["fold"], "target": MODELS[case["model"]], "rows": len(native),
        "max_archived_difference_rm": float(np.max(np.abs(prediction_rm - case["archived_prediction"]))),
        "max_shap_reconstruction_difference_native": float(np.max(np.abs(reconstructed - native))),
    }


def fit_and_explain(case):
    model_path, result_path = cache_paths(case["fold"], case["model"])
    label = f"fold {case['fold']} {MODELS[case['model']]}"
    print(f"Fitting {label}", flush=True)
    fitted = CatBoostRegressor(
        **case["settings"], loss_function="MAE", random_seed=case["seed"],
        thread_count=1, verbose=False, allow_writing_files=False,
    )
    wages = case["train_wages"]
    fitted.fit(case["train"], np.log(wages) if case["model"] == "log" else wages,
               cat_features=case["categorical"])
    pool = Pool(case["valid"], cat_features=case["categorical"], thread_count=1)
    native = fitted.predict(pool, thread_count=1)
    print(f"Computing fold-out SHAP for {label}", flush=True)
    shap = fitted.get_feature_importance(pool, type="ShapValues", thread_count=1,
                                        shap_calc_type="Regular")
    output = {"ids": case["ids"], "decile": case["decile"], "native": native,
              "phi": shap[:, :-1], "base": shap[:, -1]}
    check = check_result(output, case)
    draft_model = model_path.with_suffix(".tmp.cbm")
    fitted.save_model(str(draft_model))
    draft_model.replace(model_path)
    draft_result = result_path.with_suffix(".tmp.npz")
    np.savez_compressed(draft_result, **output)
    draft_result.replace(result_path)
    return check


def replay(workers):
    manifest, _, cases = load_inputs()
    FOLDS.mkdir(parents=True, exist_ok=True)
    with (FOLDS / ".native.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = OUT / "development_model_protocol.json"
        if manifest_path.exists() and week8.read_json(manifest_path) != manifest:
            raise ValueError(f"Existing fold files represent a different configuration: {OUT}")
        week8.save_json(manifest, manifest_path)
        checks, pending = [], []
        for case in cases:
            model_path, result_path = cache_paths(case["fold"], case["model"])
            if model_path.is_file() and result_path.is_file():
                with np.load(result_path) as result:
                    checks.append(check_result(result, case))
            else:
                pending.append(case)
        if pending:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for finished in as_completed(executor.submit(fit_and_explain, c) for c in pending):
                    result = finished.result()
                    checks.append(result)
                    print(f"Saved fold {result['fold']} {result['target']}", flush=True)
        week8.save_csv(pd.DataFrame(checks).sort_values(["fold", "target"]), OUT / "fold_replay_checks.csv")
        print(f"Verified {len(checks)} out-of-fold explanations across both wage scales.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    replay(parser.parse_args().workers)
