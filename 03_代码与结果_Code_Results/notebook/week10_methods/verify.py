"""Independent replay checks for private predictions. Never exports person-level results."""

import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from .data import (
    HERE,
    OUT,
    PLAN,
    PRIVATE,
    RULE,
    check,
    load,
    sha,
    split,
)
from .duplicates import groups, keys, matched, schemas
from .linear import DIRECT, DUAN, MEDIAN, RAW, median_regression


def table(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def private(name, d):
    x = pd.read_csv(PRIVATE / (name + ".csv"), float_precision="round_trip").set_index(
        "source_row_id", verify_integrity=True
    )
    check(len(x) == len(d.y), "Invalid output length")
    return x.loc[d.x.index]


def independent_scores(d, p, row):
    e = p - d.y
    a = d.decile == 10
    target = [
        row.mae_rm,
        row.rmse_rm,
        row.r2,
        row.bias_rm,
        row.weighted_mae_rm,
        row.d10_mae_rm,
        row.d10_bias_rm,
    ]
    actual = [
        mean_absolute_error(d.y, p),
        np.sqrt(mean_squared_error(d.y, p)),
        r2_score(d.y, p),
        e.mean(),
        mean_absolute_error(d.y, p, sample_weight=d.weight),
        np.mean(abs(e[a])),
        e[a].mean(),
    ]
    np.testing.assert_allclose(actual, target, atol=1e-7, rtol=0)


def validate(include_family=True):
    d = load()
    linear = table("linear_scores")
    diag = table("linear_diagnostics")
    paired = table("matched_log_absolute")
    assert (
        len(diag) == 15 and np.all(diag["columns"] == diag["rank"]) and (diag["rank"] == 63).all()
    )
    assert len(linear) == 27 and len(table("linear_folds")) == 135 and len(paired) == 24
    exact = groups(d.raw)
    assert matched(exact, d.fold).sum() == 237
    tree = private("duplicate_catboost_oof", d)
    cat = table("duplicate_catboost").query("group=='All'").set_index("scheme")
    for scheme, fold in schemas(d).items():
        if scheme != "original":
            assert not matched(exact, fold).any()
        if scheme == "nonpay_13":
            assert not matched(groups(keys(d)["nonpay_13"]), fold).any()
        independent_scores(d, tree[scheme].values, cat.loc[scheme])
        pred = private("linear_oof_" + scheme, d)
        np.testing.assert_array_equal(pred.fold, fold)
        for row in linear[linear.scheme.eq(scheme)].itertuples():
            independent_scores(d, pred[row.model].values, row)
        for k, tr, va in split(fold):
            np.testing.assert_allclose(pred[MEDIAN].values[va], np.median(d.y[tr]))
            # Rebuild with a different basis. All redundant indicators are retained here,
            # and raw age is used. Linear predictions should agree in spite of the new coding.
            cols = [c for c in d.x.columns if c != "Age"]
            block = d.x.iloc[tr][cols].astype(str)
            X = pd.get_dummies(block, dtype=float)
            V = pd.get_dummies(d.x.iloc[va][cols].astype(str), dtype=float).reindex(
                columns=X.columns, fill_value=0.0
            )

            def add_age(frame, idx):
                age = d.x.Age.to_numpy()[idx]
                return np.column_stack([frame.to_numpy(), age, age**2])

            a, b = add_age(X, tr), add_age(V, va)
            model = LinearRegression().fit(a, np.c_[d.y[tr], np.log(d.y[tr])])
            raw, log = model.predict(b).T
            factor = np.mean(np.exp(np.log(d.y[tr]) - model.predict(a)[:, 1]))
            for name, target in [(RAW, raw), (DIRECT, np.exp(log)), (DUAN, np.exp(log) * factor)]:
                np.testing.assert_allclose(pred[name].values[va], target, atol=1e-4, rtol=0)
    # A synthetic cross-check of the compact LAD solver against the sklearn formulation.
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(240, 6))
    y = x @ np.arange(6) + rng.standard_t(4, size=len(x))
    a = np.c_[np.ones(len(x)), x]
    b, _ = median_regression(a, y)
    other = QuantileRegressor(quantile=0.5, alpha=0, solver="highs").fit(x, y)
    np.testing.assert_allclose(
        abs(y - a @ b).mean(), abs(y - other.predict(x)).mean(), atol=1e-7, rtol=0
    )
    m = private("matched_log_absolute_oof", d)
    for row in paired.query("fold==0").itertuples():
        field = ("tree_" if row.model == "CatBoost" else "linear_") + row.inputs
        independent_scores(d, m[field].values, row)
    assert table("matched_by_decile").rows.sum() == len(d.y)
    np.testing.assert_allclose(
        table("matched_by_decile").contribution_to_overall_rm.sum(),
        abs(m["linear_F1-add"] - d.y).mean() - abs(m["tree_F1-add"] - d.y).mean(),
    )
    if include_family:
        all_fits = private("family_oof", d)
        np.testing.assert_array_equal(all_fits.fold, d.fold)
        ranked = table("family_scores")
        assert len(ranked) == 20 and len(table("family_folds")) == 100
        for row in ranked.itertuples():
            independent_scores(d, all_fits[f"{row.model} / {row.scale} / {row.inputs}"].values, row)
            if row.inputs == "F0":
                np.testing.assert_allclose(
                    RULE["week6_scores"][row.model][row.scale], row.mae_rm, atol=0.05, rtol=0
                )
    print(
        "Verified development-only splits, metrics, independent OLS reconstruction and LAD objectives."
    )
    if include_family:
        print("Verified all ten historical scores and paired comparisons.")


def manifest():
    versions = {
        key: version(key)
        for key in [
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "catboost",
            "xgboost",
            "lightgbm",
            "threadpoolctl",
            "matplotlib",
            "nbformat",
            "nbclient",
            "ipykernel",
        ]
    }
    files = sorted(
        [*HERE.glob("*.py"), HERE / "archive.json", HERE.parent / "week10_features.json"]
    )
    artefacts = sorted([*OUT.glob("*.csv"), *OUT.glob("*.png")])
    data = {
        "python": platform.python_version(),
        "packages": versions,
        "development_rows": RULE["development_rows"],
        "holdout_evaluated": False,
        "inputs": PLAN["inputs"],
        "source_sha256": RULE["development_text_sha256"],
        "code_sha256": {f.name: sha(f.read_bytes()) for f in files},
        "summary_sha256": {f.name: sha(f.read_bytes()) for f in artefacts},
    }
    (OUT / "run_manifest.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        validate()
    manifest()
