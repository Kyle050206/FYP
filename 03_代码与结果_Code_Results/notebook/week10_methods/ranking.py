"""Replay the Week 6 outer fits with and without certificate at the archived settings.
This contrasts inputs while holding every per-fold configuration fixed. It does not repeat tuning.
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor

from .data import (
    CERT,
    EDU,
    PLAN,
    PRIVATE,
    RULE,
    SEED,
    check,
    ensure_output,
    load,
    save,
    scores,
    sha,
    split,
)
from .duplicates import cat_predict

FAMILIES = ["CatBoost", "Random Forest", "XGBoost", "LightGBM", "Decision Tree"]
SCALES = ["ln(G8)", "Original G8"]
ARMS = ["F0", "F1-add"]


def tree_estimator(name, params):
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=1, **params
        )
    if name == "LightGBM":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression", random_state=SEED, n_jobs=1, verbosity=-1, **params
        )
    if name == "Random Forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=1, **params)
    if name == "Decision Tree":
        return DecisionTreeRegressor(random_state=SEED, **params)
    raise KeyError(name)


def predict(d, x, tr, va, model, target, params):
    log = target == "ln(G8)"
    if model == "CatBoost":
        return cat_predict(x, d.y, tr, va, params, log=log, loss="RMSE")
    cats = [c for c in PLAN["categorical"] if c in x]
    builder = ColumnTransformer(
        [
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cats),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[[1, 2, 3, 4]], handle_unknown="use_encoded_value", unknown_value=-1
                ),
                [EDU],
            ),
            ("numeric", "passthrough", ["Age"]),
        ],
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )
    A = builder.fit_transform(x.iloc[tr])
    B = builder.transform(x.iloc[va])
    reg = tree_estimator(model, params)
    reg.fit(A, np.log(d.y[tr]) if log else d.y[tr])
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names", category=UserWarning
        )
        estimate = reg.predict(B)
    return np.exp(estimate) if log else estimate


def initialize():
    global DATA
    DATA = load()


def job(fold, family, target, arm):
    d = DATA
    tr, va = np.flatnonzero(d.fold != fold), np.flatnonzero(d.fold == fold)
    x = d.x if arm == "F1-add" else d.x.drop(columns=CERT)
    p = RULE["folds"][str(fold)]["week6"][family][target]
    pred = predict(d, x, tr, va, family, target, p)
    check(len(pred) == len(va) and np.isfinite(pred).all(), "Prediction incomplete")
    return pred


def replay(workers=3):
    d = load()
    ensure_output()
    # Checkpoints are private and only valid for the same source, code, and parameters.
    from importlib.metadata import version

    versions = " ".join(
        version(pkg)
        for pkg in ("catboost", "xgboost", "lightgbm", "numpy", "pandas", "scikit-learn")
    )
    key = sha(
        (d.signature + versions + json.dumps(RULE) + json.dumps(PLAN)).encode()
        + b"".join(
            Path(__file__).with_name(p).read_bytes()
            for p in ("data.py", "duplicates.py", "ranking.py")
        )
    )
    cache = PRIVATE / "replay" / key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(k, m, t, a) for k in range(1, 6) for m in FAMILIES for t in SCALES for a in ARMS]

    def cost(j):
        k, m, t, _ = j
        p = RULE["folds"][str(k)]["week6"][m][t]
        if m == "Random Forest":
            return p["n_estimators"] * p["max_features"]
        if m == "CatBoost":
            return p["iterations"] * (2 ** p["depth"]) / 1100
        return 1 if m != "Decision Tree" else 0

    files = {j: cache / f"task_{i:03}.npy" for i, j in enumerate(jobs)}
    todo = sorted([j for j in jobs if not files[j].is_file()], key=cost, reverse=True)
    if todo:
        print(f"Running {len(todo)} paired outer fits", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            futures = {pool.submit(job, *j): j for j in todo}
            for i, future in enumerate(as_completed(futures), 1):
                path = files[futures[future]]
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, future.result(), allow_pickle=False)
                tmp.replace(path)
                if i <= 5 or i % 5 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)} complete", flush=True)
    output = pd.DataFrame({"source_row_id": d.x.index, "fold": d.fold})
    rows = []
    details = []
    for m in FAMILIES:
        for t in SCALES:
            for arm in ARMS:
                pred = np.full(len(d.y), np.nan)
                for k, tr, va in split(d.fold):
                    pred[va] = np.load(files[k, m, t, arm], allow_pickle=False)
                    details.append(
                        dict(model=m, scale=t, inputs=arm, fold=k, **scores(d, pred, va))
                    )
                metrics = scores(d, pred)
                if arm == "F0":
                    old = RULE["week6_scores"][m][t]
                    check(
                        abs(metrics["mae_rm"] - old) < 0.05,
                        f"{m} {t} replay {metrics['mae_rm']} differs from {old}",
                    )
                rows.append(dict(model=m, scale=t, inputs=arm, **metrics))
                output[f"{m} / {t} / {arm}"] = pred
    df = pd.DataFrame(rows)
    df["mae_rank"] = df.groupby("inputs").mae_rm.rank(method="min").astype(int)
    df["rmse_rank"] = df.groupby("inputs").rmse_rm.rank(method="min").astype(int)
    paired = df.pivot(index=["model", "scale"], columns="inputs", values="mae_rm").reset_index()
    paired["saving_rm"] = paired.F0 - paired["F1-add"]
    folds = pd.DataFrame(details)
    a = folds.pivot(index=["model", "scale", "fold"], columns="inputs", values="mae_rm")
    wins = (a.F0 > a["F1-add"]).groupby(level=[0, 1]).sum().rename("folds_improved").reset_index()
    paired = paired.merge(wins, on=["model", "scale"]).sort_values("F1-add")
    save(paired, "certificate_effect.csv")
    save(df, "family_scores.csv")
    save(folds, "family_folds.csv")
    save(output, "family_oof.csv", private=True)
    print(paired.to_string(index=False))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=3)
    replay(arg.parse_args().workers)
