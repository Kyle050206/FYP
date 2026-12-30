"""Paired, out-of-fold linear wage baselines using the ten Week 10 predictors."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .data import CERT, PLAN, RULE, check, load, save, scores, split
from .duplicates import coassign, groups, keys, matched, schemas

MEDIAN = "Training median"
SIMPLE = "OLS G8 (linear age)"
SIMPLE_LOG = "OLS log (linear age)"
RAW = "OLS G8"
DIRECT = "OLS log, exp"
DUAN = "OLS log, Duan"
CROSS = "OLS log, cross-fit Duan"
LAD = "Median regression G8"
LADLOG = "Median regression log, exp"
MODELS = [MEDIAN, SIMPLE, SIMPLE_LOG, RAW, DIRECT, DUAN, CROSS, LAD, LADLOG]


def design(train, valid):
    """Learn the centering and indicator levels using just the training side of this split."""
    check(list(train.columns) == PLAN["inputs"] == list(valid.columns), "Unexpected predictor list")
    center = float(train.Age.mean())
    a = {"Intercept": np.ones(len(train))}
    b = {"Intercept": np.ones(len(valid))}
    for col in train.columns:
        if col == "Age":
            continue
        levels = sorted(train[col].unique())
        check(set(valid[col]).issubset(levels), f"Unseen {col} category")
        # First level is the reference. Certificate 09 is exactly the no-formal-education
        # dummy and belongs to a disconnected component. It contributes no extra degree of freedom.
        for value in levels[1:]:
            if col == CERT and value == "9":
                continue
            a[f"{col}_{value}"] = train[col].eq(value).to_numpy(float)
            b[f"{col}_{value}"] = valid[col].eq(value).to_numpy(float)
    for frame, cols in [(train, a), (valid, b)]:
        cols["Age_c"] = (frame.Age.to_numpy(float) - center) / 10
        cols["Age_c2"] = cols["Age_c"] ** 2
    A, B = np.column_stack(list(a.values())), np.column_stack(list(b.values()))
    check(list(a) == list(b), "Train and validation columns differ")
    return A, B, list(a), center


def least_squares(X, y):
    coef, _, rank, sigma = np.linalg.lstsq(X, y, rcond=None)
    check(rank == X.shape[1], "Design is not full rank")
    return coef, int(rank), float(sigma[0] / sigma[-1])


def median_regression(X, y):
    """Unpenalised 0.5 quantile regression solved as the compact LAD dual.
    Minimise y'u with -1 <= u <= 1 and X'u = 0. The equality marginals give beta.
    Verify the actual primal objective against its dual bound for every fit.
    """
    opt = linprog(y, A_eq=X.T, b_eq=np.zeros(X.shape[1]), bounds=(-1, 1), method="highs-ds")
    check(opt.success, opt.message)
    beta = opt.eqlin.marginals
    gap = abs(np.abs(y - X @ beta).sum() + opt.fun) / len(y)
    check(gap < 1e-6 and np.max(abs(X.T @ opt.x)) < 1e-5, "LAD optimality check failed")
    return beta, gap


def crossfit_smearing(data, tr, group):
    """Additional calibration, mirroring the earlier three-fold training-only procedure."""
    inner = np.zeros(len(tr), dtype=int)
    for k, (_, v) in enumerate(
        KFold(n_splits=3, shuffle=True, random_state=RULE["inner_seed"]).split(tr), 1
    ):
        inner[v] = k
    if group is not None:
        inner = coassign(group[tr], inner)
        check(not matched(group[tr], inner).any(), "Group split inside calibration")
    residuals = np.full(len(inner), np.nan)
    for k in range(1, 4):
        a, b = tr[inner != k], tr[inner == k]
        X, V, _, _ = design(data.x.iloc[a], data.x.iloc[b])
        beta, _, _ = least_squares(X, np.log(data.y[a]))
        residuals[inner == k] = np.log(data.y[b]) - V @ beta
    check(np.isfinite(residuals).all(), "Incomplete inner calibration")
    return float(np.exp(residuals).mean())


def fit_fold(data, tr, va, group):
    A, B, terms, center = design(data.x.iloc[tr], data.x.iloc[va])
    y = data.y[tr]
    response = np.column_stack([y, np.log(y)])
    coef, rank, cond = least_squares(A, response)
    plain, _, _ = least_squares(A[:, :-1], response)
    raw, gap = median_regression(A, y)
    log, gap_log = median_regression(A, np.log(y))
    smearing = float(np.exp(np.log(y) - A @ coef[:, 1]).mean())
    cross = crossfit_smearing(data, tr, group)
    back = np.exp(B @ coef[:, 1])
    fitted = {
        MEDIAN: np.repeat(np.median(y), len(va)),
        SIMPLE: B[:, :-1] @ plain[:, 0],
        SIMPLE_LOG: np.exp(B[:, :-1] @ plain[:, 1]),
        RAW: B @ coef[:, 0],
        DIRECT: back,
        DUAN: back * smearing,
        CROSS: back * cross,
        LAD: B @ raw,
        LADLOG: np.exp(B @ log),
    }
    meta = {
        "training_rows": len(tr),
        "validation_rows": len(va),
        "columns": A.shape[1],
        "rank": rank,
        "condition_number": cond,
        "training_mean_age": center,
        "duan": smearing,
        "crossfit_duan": cross,
        "median_train_rm": np.median(y),
        "lad_mean_gap": gap,
        "lad_log_mean_gap": gap_log,
    }
    coefficients = pd.DataFrame(
        {
            "term": terms,
            "raw_ols": coef[:, 0],
            "log_ols": coef[:, 1],
            "raw_lad": raw,
            "log_lad": log,
        }
    )
    return fitted, meta, coefficients


def run():
    d = load()
    checks = []
    all_scores = []
    fold_scores = []
    coef = []
    clipped = []
    with threadpool_limits(limits=1):
        for scheme, fold in schemas(d).items():
            group = (
                None
                if scheme == "original"
                else groups(keys(d)["all_15" if scheme == "exact_15" else "nonpay_13"])
            )
            oof = {m: np.full(len(d.y), np.nan) for m in MODELS}
            visits = np.zeros(len(fold), int)
            for k, tr, va in split(fold):
                check(not set(tr).intersection(va), "Fold overlap")
                visits[va] += 1
                fitted, meta, coefs = fit_fold(d, tr, va, group)
                checks.append(dict(scheme=scheme, fold=k, **meta))
                if scheme == "original":
                    coef.append(coefs.assign(fold=k))
                for name in MODELS:
                    oof[name][va] = fitted[name]
                    s = scores(d, oof[name], va)
                    fold_scores.append(dict(scheme=scheme, fold=k, model=name, **s))
                print(scheme, k, "rank", meta["rank"], "of", meta["columns"], flush=True)
            check((visits == 1).all(), "Each row must have exactly one out-of-fold prediction")
            for name, pred in oof.items():
                ev = scores(d, pred)
                all_scores.append(dict(scheme=scheme, model=name, **ev))
                if ev["negatives"]:
                    alt = scores(d, np.maximum(pred, 0))
                    clipped.append(
                        {
                            "scheme": scheme,
                            "model": name,
                            "negative_count": ev["negatives"],
                            "original_mae": ev["mae_rm"],
                            "zero_floor_mae": alt["mae_rm"],
                            "original_rmse": ev["rmse_rm"],
                            "zero_floor_rmse": alt["rmse_rm"],
                        }
                    )
            save(
                pd.DataFrame(dict(source_row_id=d.raw.index, fold=fold, **oof)),
                "linear_oof_" + scheme + ".csv",
                private=True,
            )
    result = pd.DataFrame(all_scores)
    checks = pd.DataFrame(checks)
    save(checks, "linear_diagnostics.csv")
    save(result, "linear_scores.csv")
    save(pd.DataFrame(fold_scores), "linear_folds.csv")
    save(pd.DataFrame(clipped), "negative_predictions.csv")
    save(pd.concat(coef), "linear_coefficients.csv", private=True)
    print(
        result.loc[result.scheme == "original"]
        .sort_values("mae_rm")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
