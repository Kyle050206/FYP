"""Evaluate the two fitted wage functions on identical finite SHAP reference sets."""

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import week8_catboost_loss_experiment as week8
import week9_shap_replay as replay


PANEL_PER_FOLD_DECILE = 12
BACKGROUND_PER_TRAINING_DECILE = 2
PANEL_SEED = 90831
PREDICTION_BATCH = 8
PAIRS_PATH = week8.PROJECT / "results/week9/error_diagnostics/v1/d10_matched_pairs.csv"
FUNCTIONS = ("raw_rm", "log_rm", "log_native")


def historical_example():
    pairs = pd.read_csv(PAIRS_PATH, float_precision="round_trip")
    eligible = pairs.loc[
        pairs["severe_industry"].eq("C · Manufacturing")
        & pairs["severe_occupation"].eq("Technicians and Associate Professionals")
        & pairs["accurate_industry"].eq("P · Education")
        & pairs["accurate_occupation"].eq("Professionals")
    ]
    return eligible.sort_values(
        ["actual_wage_gap_pct", "fold", "severe_row_id", "accurate_row_id"]
    ).iloc[0]


def make_panel(case, example):
    fold = case["fold"]
    rng = np.random.default_rng(np.random.SeedSequence([PANEL_SEED, fold, 0]))
    selected = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(case["decile"] == decile), PANEL_PER_FOLD_DECILE, replace=False)
        for decile in range(1, 11)
    ]))
    focus = np.empty(0, dtype=int)
    if fold == example["fold"]:
        example_ids = example[["severe_row_id", "accurate_row_id"]].to_numpy(dtype=int)
        focus = np.flatnonzero(np.isin(case["ids"], example_ids))
        np.testing.assert_array_equal(np.sort(case["ids"][focus]), np.sort(example_ids))
        np.testing.assert_array_equal(case["decile"][focus], [10, 10])
    panel = np.union1d(selected, focus)
    rng = np.random.default_rng(np.random.SeedSequence([PANEL_SEED, fold, 1]))
    strata = np.array_split(np.argsort(case["train_wages"], kind="stable"), 10)
    reference = np.concatenate([
        rng.choice(stratum, BACKGROUND_PER_TRAINING_DECILE, replace=False) for stratum in strata
    ])
    reference_ids = case["train"].index.to_numpy()[reference]
    if np.intersect1d(reference_ids, case["ids"]).size:
        raise ValueError("A reference row is in its own validation fold.")
    return panel, np.isin(panel, selected), reference, reference_ids


def coalition_path(fold):
    return replay.FOLDS / f"fold_{fold:02d}_coalitions.npz"


def fit_free_coalitions(raw, log, panel, reference):
    feature_count = raw["valid"].shape[1]
    if feature_count != 9:
        raise ValueError("Exact 512-subset enumeration assumes the archived nine features.")
    masks = ((np.arange(1 << feature_count)[:, None] >> np.arange(feature_count)) & 1).astype(bool)
    columns = raw["valid"].columns.tolist()
    categorical = [columns.index(name) for name in raw["categorical"]]
    validation = raw["valid"].iloc[panel].to_numpy(dtype=object)
    background = raw["train"].iloc[reference].to_numpy(dtype=object)
    models = {}
    for arm in replay.MODELS:
        path, native_result = replay.cache_paths(raw["fold"], arm)
        if not path.is_file() or not native_result.is_file():
            raise FileNotFoundError(f"Run the native fold replay first: {path}")
        model = CatBoostRegressor()
        model.load_model(str(path))
        models[arm] = model
    coalitions = {f: np.empty((len(panel), len(masks))) for f in FUNCTIONS}
    for start in range(0, len(panel), PREDICTION_BATCH):
        stop = min(start + PREDICTION_BATCH, len(panel))
        hybrids = np.where(
            masks[None, :, None, :],
            validation[start:stop, None, None, :],
            background[None, None, :, :],
        )
        pool = Pool(hybrids.reshape(-1, feature_count), cat_features=categorical,
                    feature_names=columns, thread_count=1)
        shape = (stop - start, len(masks), len(reference))
        raw_prediction = models["raw"].predict(pool, thread_count=1).reshape(shape)
        log_prediction = models["log"].predict(pool, thread_count=1).reshape(shape)
        coalitions["raw_rm"][start:stop] = raw_prediction.mean(axis=2)
        coalitions["log_rm"][start:stop] = np.exp(log_prediction).mean(axis=2)
        coalitions["log_native"][start:stop] = log_prediction.mean(axis=2)
    check_coalitions(coalitions, raw, log, panel)
    return coalitions


def check_coalitions(values, raw, log, panel):
    expected_shape = (len(panel), 1 << raw["valid"].shape[1])
    for key in FUNCTIONS:
        matrix = values[key]
        if matrix.shape != expected_shape or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid model evaluations for {key}.")
        np.testing.assert_allclose(matrix[:, 0], matrix[0, 0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(values["raw_rm"][:, -1], raw["archived_prediction"][panel],
                               rtol=0, atol=1e-7)
    np.testing.assert_allclose(values["log_rm"][:, -1], log["archived_prediction"][panel],
                               rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.exp(values["log_native"][:, -1]), values["log_rm"][:, -1],
                               rtol=5e-12, atol=1e-9)


def save_coalitions(raw, log, example):
    fold = raw["fold"]
    panel, sampled, reference, reference_ids = make_panel(raw, example)
    path = coalition_path(fold)
    metadata = {"ids": raw["ids"][panel], "sampled": sampled, "reference_ids": reference_ids}
    if path.is_file():
        with np.load(path) as values:
            for name, expected in metadata.items():
                np.testing.assert_array_equal(values[name], expected)
            check_coalitions(values, raw, log, panel)
        return f"Fold {fold} coalition cache verified ({len(panel)} rows)"
    print(f"Evaluating both wage functions on fold {fold} ({len(panel)} validation rows)", flush=True)
    values = fit_free_coalitions(raw, log, panel, reference)
    draft = path.with_suffix(".tmp.npz")
    np.savez_compressed(draft, **metadata, **values)
    draft.replace(path)
    return f"Fold {fold} coalition values saved ({len(panel)} rows)"


def evaluate(workers, requested_folds=None):
    model_protocol, _, cases = replay.load_inputs()
    saved_protocol = week8.read_json(replay.OUT / "development_model_protocol.json")
    if saved_protocol != model_protocol:
        raise ValueError("The reference-panel run must use the archived fold fits.")
    example = historical_example()
    protocol = {
        "features": model_protocol["features"],
        "evaluation_sample_per_validation_fold_and_wage_decile": PANEL_PER_FOLD_DECILE,
        "reference_sample_per_training_fold_and_wage_decile": BACKGROUND_PER_TRAINING_DECILE,
        "random_seed": PANEL_SEED,
        "reference_method": "Equal-weight reference rows, two per training-fold wage-rank decile.",
        "example": {
            "fold": int(example["fold"]), "manufacturing_technician_id": int(example["severe_row_id"]),
            "education_professional_id": int(example["accurate_row_id"]),
            "selection": "Smallest actual wage gap among the archived same-fold pairs in these groups.",
        },
        "match_archive_sha256": week8.digest(PAIRS_PATH),
        "model_protocol_sha256": week8.digest(replay.OUT / "development_model_protocol.json"),
        "coalition_code_sha256": week8.digest(Path(__file__)),
    }
    file = replay.OUT / "reference_panel_protocol.json"
    by_fold = {(c["fold"], c["model"]): c for c in cases}
    folds = requested_folds or range(1, model_protocol["folds"] + 1)
    with (replay.FOLDS / ".coalitions.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if file.exists() and week8.read_json(file) != protocol:
            raise ValueError("The reference-panel files use a different protocol.")
        week8.save_json(protocol, file)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            tasks = [
                executor.submit(save_coalitions, by_fold[fold, "raw"], by_fold[fold, "log"], example)
                for fold in folds
            ]
            for finished in as_completed(tasks):
                print(finished.result(), flush=True)


def effects(values, feature_count, pair_indices):
    """Return feature SHAP and the combined contribution for each unordered pair."""
    subsets = np.arange(1 << feature_count)
    cardinality = np.array([int(subset).bit_count() for subset in subsets])
    phi = np.empty((len(values), feature_count))
    for feature in range(feature_count):
        bit = 1 << feature
        s = subsets[(subsets & bit) == 0]
        weights = np.array([1 / (feature_count * comb(feature_count - 1, k)) for k in cardinality[s]])
        phi[:, feature] = (values[:, s | bit] - values[:, s]) @ weights
    np.testing.assert_allclose(values[:, 0] + phi.sum(axis=1), values[:, -1],
                               rtol=5e-12, atol=1e-8)
    pairs = np.empty((len(values), len(pair_indices)))
    for idx, (i, j) in enumerate(pair_indices):
        a, b = 1 << i, 1 << j
        s = subsets[(subsets & (a | b)) == 0]
        weights = np.array([
            1 / ((feature_count - 1) * comb(feature_count - 2, k)) for k in cardinality[s]
        ])
        difference = values[:, s | a | b] - values[:, s | a] - values[:, s | b] + values[:, s]
        pairs[:, idx] = difference @ weights
    return phi, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fold", type=int, choices=range(1, 6), action="append")
    args = parser.parse_args()
    evaluate(args.workers, args.fold)
