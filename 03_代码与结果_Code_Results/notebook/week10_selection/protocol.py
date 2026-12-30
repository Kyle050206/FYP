"""The prospective rules for the ten-input, development-only selection."""

import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from sklearn.model_selection import KFold

from week10_methods.data import PLAN, ROOT, RULE, check, sha

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/week10/unified_selection/v1"
PRIVATE = OUT / "private"
FAMILIES = ["CatBoost", "XGBoost", "LightGBM"]
SCALES = ["raw", "log"]
LOSSES = ["L2", "L1"]
SCOPES = [1, 2, 3, 4, 5, 0]  # 0 means all development records for the final three-fold selection
BOOST = [f"{f}_{s}_{l}" for f in FAMILIES for s in SCALES for l in LOSSES]
LINEAR = [
    "Training median",
    "OLS G8 (linear age)",
    "OLS log (linear age)",
    "OLS G8",
    "OLS log, exp",
    "OLS log, Duan",
    "OLS log, cross-fit Duan",
    "Median regression G8",
    "Median regression log, exp",
]
GRID = list(range(100, 2401, 100))
N = 24
SEED = 42
SPACES = {
    "CatBoost": {
        "learning_rate": [0.015, 0.20],
        "depth": [4, 6, 8, 10],
        "l2_leaf_reg": [0.10, 30.0],
    },
    "XGBoost": {
        "learning_rate": [0.015, 0.20],
        "max_depth": [3, 5, 7],
        "min_child_weight": [1, 3, 10],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    },
    "LightGBM": {
        "learning_rate": [0.015, 0.20],
        "max_depth": [-1, 8, 12],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [10, 30, 60],
    },
}


def samples(family):
    space = SPACES[family]
    # Stratified random coverage in each dimension. No label information or Week 6 winners.
    points = qmc.LatinHypercube(d=len(space), seed=SEED + FAMILIES.index(family)).random(N)
    result = []
    for point in points:
        cfg = {}
        for u, (key, values) in zip(point, space.items()):
            if key in ("learning_rate", "l2_leaf_reg"):
                cfg[key] = float(np.exp(np.log(values[0]) + u * np.log(values[1] / values[0])))
            else:
                cfg[key] = values[int(u * len(values))]
        result.append(cfg)
    return result


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing." + str(os.getpid()))
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def save_json(path, obj):
    atomic_text(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def setup():
    PRIVATE.mkdir(exist_ok=True, parents=True)
    atomic_text(PRIVATE / ".gitignore", "*\n")


def freeze():
    setup()
    linear_sources = HERE.parent / "week10_methods"
    files = [
        HERE / "protocol.py",
        HERE / "engine.py",
        HERE / "search.py",
        HERE.parent / "week10_features.json",
        *[linear_sources / p for p in ["data.py", "linear.py", "duplicates.py", "archive.json"]],
    ]
    spec = dict(
        version="F1-unified-v1",
        eligible_inputs=PLAN["inputs"],
        categorical=PLAN["categorical"],
        target=PLAN["target"],
        development_rows=RULE["development_rows"],
        holdout_evaluated=False,
        data_digest=RULE["development_text_sha256"],
        outer_seed=RULE["outer_seed"],
        inner_seed=RULE["inner_seed"],
        outer_folds=5,
        inner_folds=3,
        seed=SEED,
        source_order="Original Week 6, verified by training and validation hashes",
        objective="Lowest unrounded arithmetic mean of three validation MAEs in RM. Each record equally weighted within fold.",
        comparison="One selection per arm plus one joint selection across linear and boosting methods within each training partition.",
        exact_ties="Listed arm order, fewer rounds, lower candidate identifier.",
        outer_use="Evaluation only. Reapply the same three-fold selection on all development records for deployment.",
        sampling="24 Latin hypercube draws per family. Learning rate and leaf regularisation are log-uniform. Other axes are discrete.",
        sampling_seeds={m: SEED + j for j, m in enumerate(FAMILIES)},
        space=SPACES,
        parameters={f: samples(f) for f in FAMILIES},
        rounds=GRID,
        refit_rounds="CatBoost uses the 2400-round trajectory truncated to the selected prefix. XGBoost and LightGBM use the selected length, verified against staged predictions.",
        default_changes="Prefix pilot detected CatBoost max_ctr_complexity differing between 100 and 200 rounds. Use a common training horizon.",
        training_weights=False,
        candidate_order=LINEAR + BOOST,
        targets=SCALES,
        losses=LOSSES,
        back_transform="exp for log boosted predictions. No smearing in the boosted grid.",
        duplicate_policy="Keep original folds and all rows. Repeat grouped sensitivity for the chosen boosting specification.",
        survey_check="Unweighted selection. Match each selected-arm fold setting and only change training weights, scaled to mean one.",
        versions={
            key: version(key)
            for key in [
                "numpy",
                "scipy",
                "pandas",
                "scikit-learn",
                "catboost",
                "xgboost",
                "lightgbm",
            ]
        },
        python=sys.version.split()[0],
        code={p.name: sha(p.read_bytes()) for p in files},
    )
    file = OUT / "protocol.json"
    if file.exists():
        check(
            json.loads(file.read_text()) == spec,
            "Protocol or numerical environment changed. Preserve the previous run.",
        )
    else:
        save_json(file, spec)
    return spec, sha(file.read_bytes())


def partition(d, scope):
    if scope == 0:
        return np.arange(len(d.y)), np.array([], dtype=int)
    return np.flatnonzero(d.fold != scope), np.flatnonzero(d.fold == scope)


def inner_splits(d, scope):
    train, outer = partition(d, scope)
    kf = KFold(n_splits=3, shuffle=True, random_state=RULE["inner_seed"])
    for j, (a, b) in enumerate(kf.split(train), 1):
        yield j, train[a], train[b]
