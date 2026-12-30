"""Fitted predictors take the ten recoded fields. Raw microdata and model files stay local."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from week10_methods.data import CERT, PLAN, check, sha
from week10_methods.duplicates import cat_frame
from week10_methods.linear import (
    CROSS,
    DIRECT,
    DUAN,
    LAD,
    LADLOG,
    MEDIAN,
    SIMPLE,
    SIMPLE_LOG,
    crossfit_smearing,
    design,
    least_squares,
    median_regression,
)

from .engine import raw_predict, ringgit, train, transform
from .protocol import BOOST, GRID


def validate(x):
    if set(x.columns) != set(PLAN["inputs"]) or x.columns.duplicated().any():
        raise ValueError("Supply exactly the ten recoded F1 inputs")
    x = x.loc[:, PLAN["inputs"]].copy()
    check(not x.isna().any().any(), "Missing predictors")
    x[CERT] = x[CERT].astype(str).str.lstrip("0")
    check(set(x[CERT]).issubset(PLAN["certificate_codes"]), "Invalid certificate code")
    return x


@dataclass
class Predictor:
    arm: str
    model: object
    preprocessing: object

    def predict(self, x):
        x = validate(x)
        if self.arm in BOOST:
            f = self.arm.split("_")[0]
            b = cat_frame(x)[0] if f == "CatBoost" else self.preprocessing.transform(x)
            return ringgit(raw_predict(self.model, b, f), self.arm)
        if self.arm == MEDIAN:
            return np.full(len(x), self.model)
        meta = self.preprocessing
        cols = [np.ones(len(x))]
        for name, levels in meta["levels"].items():
            check(set(x[name]).issubset(levels), "Unseen level in linear predictor")
            for value in levels[1:]:
                if name == CERT and value == "9":
                    continue
                cols.append(x[name].eq(value).to_numpy(float))
        age = (x.Age.to_numpy(float) - meta["center"]) / 10
        cols.append(age)
        if self.arm not in (SIMPLE, SIMPLE_LOG):
            cols.append(age**2)
        raw = np.column_stack(cols) @ self.model
        return np.exp(raw) * meta["smearing"] if meta["log"] else raw


def fit_linear(d, tr, arm):
    y = d.y[tr]
    if arm == MEDIAN:
        return Predictor(arm, float(np.median(y)), None)
    x = d.x.iloc[tr]
    levels = {c: sorted(x[c].unique()) for c in x.columns if c != "Age"}
    X, _, _, center = design(x, x.iloc[:0])
    if arm in (SIMPLE, SIMPLE_LOG):
        X = X[:, :-1]
    log = arm in (DIRECT, DUAN, CROSS, SIMPLE_LOG, LADLOG)
    target = np.log(y) if log else y
    if arm in (LAD, LADLOG):
        coef, _ = median_regression(X, target)
    else:
        coef, _, _ = least_squares(X, target)
    smear = 1.0
    if arm == DUAN:
        smear = np.mean(np.exp(np.log(y) - X @ coef))
    if arm == CROSS:
        smear = crossfit_smearing(d, tr, None)
    return Predictor(arm, coef, dict(levels=levels, center=center, log=log, smearing=smear))


def fit_boost(d, tr, va, arm, params, rounds, weighted=False):
    f = arm.split("_")[0]
    a, b, enc = transform(d.x, tr, va, f)
    horizon = GRID[-1] if f == "CatBoost" else rounds
    model = train(a, d.y[tr], arm, params, horizon, d.weight[tr] if weighted else None)
    if f == "CatBoost" and rounds < horizon:
        probe = b if len(va) > 0 else a.iloc[:256]
        prefix = model.predict(probe, ntree_end=rounds, thread_count=1)
        model.shrink(rounds)
        np.testing.assert_allclose(
            model.predict(probe, thread_count=1), prefix, rtol=1e-9, atol=1e-8
        )
    if f == "CatBoost":
        check(model.tree_count_ == rounds, "Wrong CatBoost tree count")
    return Predictor(arm, model, enc)


def persist(obj, path, x):
    """Only load models produced by a trusted run. The saved SHA checks file integrity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    joblib.dump(obj, tmp, compress=2)
    expected = obj.predict(x)
    restored = joblib.load(tmp)
    observed = restored.predict(x)
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-6)
    tmp.replace(path)
    return sha(path.read_bytes()), float(np.max(abs(observed - expected)))
