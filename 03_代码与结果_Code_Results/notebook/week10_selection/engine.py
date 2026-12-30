"""Train fold-local model pipelines. Scores are calculated on the original RM scale."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from week10_methods.data import EDU, PLAN, check
from week10_methods.duplicates import cat_frame

from .protocol import GRID, SEED


def encoder():
    return ColumnTransformer(
        [
            (
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                PLAN["categorical"],
            ),
            (
                "ordered",
                OrdinalEncoder(
                    categories=[[1, 2, 3, 4]], handle_unknown="use_encoded_value", unknown_value=-1
                ),
                [EDU],
            ),
            ("age", "passthrough", ["Age"]),
        ],
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )


def transform(x, tr, va, family):
    if family == "CatBoost":
        a, cat = cat_frame(x.iloc[tr])
        b, _ = cat_frame(x.iloc[va])
        return a, b, None
    enc = encoder()
    a = enc.fit_transform(x.iloc[tr])
    b = enc.transform(x.iloc[va]) if len(va) else None
    return a, b, enc


def regressor(family, loss, params, rounds):
    if family == "CatBoost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            **params,
            iterations=rounds,
            loss_function="MAE" if loss == "L1" else "RMSE",
            random_seed=SEED,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    if family == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            **params,
            objective="reg:absoluteerror" if loss == "L1" else "reg:squarederror",
            tree_method="hist",
            n_estimators=rounds,
            n_jobs=1,
            random_state=SEED,
        )
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        **params,
        objective="regression_l1" if loss == "L1" else "regression",
        n_estimators=rounds,
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def train(a, y, arm, params, rounds, weights=None):
    family, scale, loss = arm.split("_")
    fit = regressor(family, loss, params, rounds)
    kwargs = {"cat_features": PLAN["categorical"]} if family == "CatBoost" else {}
    if weights is not None:
        check(np.isfinite(weights).all() and np.min(weights) > 0, "Invalid training weights")
        kwargs["sample_weight"] = weights / weights.mean()
    fit.fit(a, np.log(y) if scale == "log" else y, **kwargs)
    return fit


def ringgit(raw, arm):
    values = np.asarray(raw, dtype=np.float64)
    if arm.split("_")[1] == "log":
        values = np.exp(values)
    check(np.isfinite(values).all(), "Nonfinite predictions in RM")
    return values


def raw_predict(model, b, family):
    if family == "LightGBM":
        return model.booster_.predict(b, num_threads=1)
    if family == "CatBoost":
        return model.predict(b, thread_count=1)
    return model.predict(b)


def stages(model, b, family, grid):
    if family == "CatBoost":
        yield from model.staged_predict(b, eval_period=grid[0], thread_count=1)
    elif family == "XGBoost":
        from xgboost import DMatrix

        matrix = DMatrix(b, nthread=1)
        booster = model.get_booster()
        for k in grid:
            yield booster.predict(matrix, iteration_range=(0, k))
    else:
        booster = model.booster_
        predictions = np.zeros(b.shape[0])
        start = 0
        for k in grid:
            if start < booster.current_iteration():
                predictions += booster.predict(
                    b, start_iteration=start, num_iteration=k - start, raw_score=True, num_threads=1
                )
            start = k
            yield predictions.copy()


def curve(a, b, y_train, y_validation, arm, params, grid=GRID):
    family = arm.split("_")[0]
    model = train(a, y_train, arm, params, grid[-1])
    values = []
    for raw in stages(model, b, family, grid):
        values.append(float(np.mean(abs(ringgit(raw, arm) - y_validation))))
    check(len(values) == len(grid) and min(values) > 0, "Incomplete curve")
    np.testing.assert_allclose(raw, raw_predict(model, b, family), atol=2e-5, rtol=1e-6)
    return values
