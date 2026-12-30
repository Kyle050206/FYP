"""Compare four feature sets on the archived development folds."""

import argparse
import fcntl
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import week8_catboost_loss_experiment as week8


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "results/week9/feature_ablation/v1"
CERTIFICATE = "Highest_Certificate_Obtained"
FIELD = "Field_of_Study"
EDUCATION = "Educational_Attainment"
ARMS = {
    "F0": (),
    "F1": (CERTIFICATE,),
    "F2": (FIELD,),
    "F3": (CERTIFICATE, FIELD),
}
TARGET = "ln(G8)"
LOSS = "RMSE"
UNRECORDED = "<unrecorded>"


def load_extra_features(data, x, wages, target):
    ids = set(x.index)
    raw = pd.read_csv(
        data,
        usecols=[CERTIFICATE, FIELD, EDUCATION, target],
        dtype={name: "string" for name in (CERTIFICATE, FIELD, EDUCATION)},
        keep_default_na=False,
        skiprows=lambda line: line > 0 and line - 1 not in ids,
    )
    raw.index = pd.Index(sorted(ids), name=x.index.name)
    raw = raw.loc[x.index]
    np.testing.assert_allclose(raw[target], wages, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(raw[EDUCATION], x[EDUCATION].astype(str))
    extra = raw[[CERTIFICATE, FIELD]].apply(lambda column: column.str.strip())
    if extra.eq(UNRECORDED).any().any():
        raise ValueError(f"Input data already uses the reserved category {UNRECORDED!r}.")
    return extra.mask(extra.eq(""), UNRECORDED)


def archived_reference(archive, x, wages, splits, deciles, setup_hash, data_hash):
    manifest = week8.read_json(week8.OUT / "completed.json")
    archived_environment = week8.read_json(archive / "environment.json")["packages"]
    signature = {
        "development_rows": len(x),
        "test_evaluated": False,
        "loader_setup_sha256": setup_hash,
        "development_sha256": data_hash,
        "experiment_sha256": week8.digest(Path(week8.__file__)),
    }
    if any(manifest[key] != value for key, value in signature.items()):
        raise ValueError("The Week 8 baseline inputs do not match this development data and loader.")

    settings_path = week8.OUT / "selected_parameters.csv"
    params = pd.read_csv(settings_path)
    params = params.loc[params.target.eq(TARGET) & params.loss.eq(LOSS)].set_index("fold")
    if set(params.index) != set(range(1, len(splits) + 1)) or not params.index.is_unique:
        raise ValueError("Missing or repeated Week 8 parameters.")
    if not params.source.eq("archived 48-candidate search").all():
        raise ValueError("The Week 8 parameters must come from the squared-loss inner search.")
    settings = {int(fold): week8.settings_key(text) for fold, text in params.settings.items()}
    for fold, setting in settings.items():
        candidates = manifest["per_fold_candidates"][str(fold)]
        if setting not in [week8.settings_key(json.dumps(item)) for item in candidates]:
            raise ValueError(f"Week 8 parameters disagree with the run manifest for fold {fold}.")

    reference_path = week8.OUT / "fixed_predictions.csv"
    reference = pd.read_csv(reference_path, float_precision="round_trip")
    reference = reference.loc[reference.target.eq(TARGET) & reference.loss.eq(LOSS)]
    if len(reference) != len(x) or not reference.source_row_id.is_unique:
        raise ValueError("Week 8 baseline predictions are incomplete or duplicated.")
    for fold, (_, valid) in enumerate(splits, 1):
        rows = reference.loc[reference.fold.eq(fold)]
        ids = x.index[valid]
        np.testing.assert_array_equal(rows.source_row_id, ids)
        np.testing.assert_array_equal(rows.wage_decile, deciles.loc[ids])
        np.testing.assert_allclose(rows.actual_rm, wages.loc[ids], atol=1e-9, rtol=0)
    overall = week8.metrics(reference)
    saved = pd.read_csv(week8.OUT / "fixed_summary.csv")
    saved = saved.loc[saved.target.eq(TARGET) & saved.loss.eq(LOSS)].iloc[0]
    np.testing.assert_allclose(list(overall.values()), saved[list(overall)].to_numpy(dtype=float))

    comparable = version("catboost") == archived_environment["catboost"]
    return (settings, reference.set_index("source_row_id"), comparable,
            week8.digest(settings_path), week8.digest(reference_path))


def fit_job(arm, fold, train, valid, wages, categories, seed, settings):
    start = time.monotonic()
    prediction = week8.fit_predict(train, valid, wages, categories, seed, TARGET, LOSS, settings)
    return arm, fold, prediction, time.monotonic() - start


def run(workers):
    archive, data, protocol, week6, x, wages, splits, deciles, setup_hash, data_hash = week8.setup()
    extra = load_extra_features(data, x, wages, protocol["target"])
    settings, reference, reuse, settings_hash, reference_hash = archived_reference(
        archive, x, wages, splits, deciles, setup_hash, data_hash
    )
    seed = protocol["search_seed"]
    versions = {pkg: version(pkg) for pkg in ("catboost", "numpy", "pandas", "scikit-learn")}
    metadata = {
        "development_rows": len(x),
        "outer_folds": len(splits),
        "d10_rows": int(deciles.eq(10).sum()),
        "holdout_evaluated": False,
        "model": "CatBoostRegressor",
        "target": TARGET,
        "training_loss": LOSS,
        "back_transform": "exp",
        "random_seed": seed,
        "fit_threads": 1,
        "feature_sets": {arm: list(x.columns) + list(cols) for arm, cols in ARMS.items()},
        "missing_category": UNRECORDED,
        "baseline": "Week 8 fixed predictions" if reuse else "refit in current CatBoost version",
        "archived_settings_sha256": settings_hash,
        "archived_predictions_sha256": reference_hash,
        "settings_by_fold": {str(fold): json.loads(text) for fold, text in settings.items()},
        "loader_setup_sha256": setup_hash,
        "development_sha256": data_hash,
        "extra_features_sha256": hashlib.sha256(extra.to_csv(lineterminator="\n").encode()).hexdigest(),
        "script_sha256": week8.digest(Path(__file__)),
        "versions": versions,
    }
    oof_path = OUTPUT / "oof_predictions.csv"
    manifest_path = OUTPUT / "run_manifest.json"
    if oof_path.is_file() and manifest_path.is_file():
        cached = week8.read_json(manifest_path)
        if cached == {**metadata, "oof_sha256": week8.digest(oof_path)}:
            print(f"Verified and reused {len(x):,} paired development predictions.", flush=True)
            return

    print(f"Matched {len(x):,} development rows and {len(splits)} archived validation folds.", flush=True)
    print(f"F0 source: {metadata['baseline']}.", flush=True)
    oof = pd.DataFrame({
        "actual_rm": wages,
        "wage_decile": deciles,
        "education_level": x[EDUCATION].astype(int),
        "field_recorded": extra[FIELD].ne(UNRECORDED),
        "fold": reference.fold,
    })
    if reuse:
        oof["F0"] = reference.prediction_rm

    # The historical transformation only casts types. Every model is fit using
    # its outer training partition, and every feature set gets the same settings within a fold.
    base = week6["prepare_catboost_frame"](x)
    categories = week6["CATBOOST_CATEGORICAL_FEATURES"]
    jobs = []
    for arm, cols in ARMS.items():
        if arm == "F0" and reuse:
            continue
        fields = list(cols)
        frame = base.join(extra[fields])
        for fold, (train, valid) in enumerate(splits, 1):
            jobs.append((arm, fold, frame.iloc[train], frame.iloc[valid], wages.iloc[train].to_numpy(),
                         categories + fields, seed, settings[fold]))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fit_job, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            arm, fold, prediction, seconds = future.result()
            ids = x.index[splits[fold - 1][1]]
            oof.loc[ids, arm] = prediction
            print(f"Fit {done}/{len(futures)} | {arm} · fold {fold} · {seconds:.1f}s", flush=True)

    prediction_columns = oof[list(ARMS)].to_numpy()
    if not np.isfinite(prediction_columns).all() or (prediction_columns <= 0).any():
        raise ValueError("Incomplete or invalid out-of-fold predictions.")
    oof = oof[[*oof.columns.difference(ARMS, sort=False), *ARMS]]
    week8.save_csv(oof.sort_index().reset_index(), oof_path)
    week8.save_json({**metadata, "oof_sha256": week8.digest(oof_path)}, manifest_path)
    print(f"Saved {len(oof):,} paired predictions to {oof_path}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.workers)


if __name__ == "__main__":
    main()

