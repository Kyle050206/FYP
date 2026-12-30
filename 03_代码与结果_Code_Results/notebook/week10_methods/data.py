"""Archive-compatible row order and transforms for the 2022 development sample."""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "data/fulldata.csv"
OUT = ROOT / "results/week10/development_review/v1"
PRIVATE = OUT / "private"
RULE = json.loads((HERE / "archive.json").read_text())
PLAN = json.loads((HERE.parent / "week10_features.json").read_text())
EDU = "Educational_Attainment"
CERT = "Highest_Certificate_Obtained"
TARGET = PLAN["target"]
SEED = RULE["fit_seed"]
OCC = (
    "Armed Forces",
    "Managers",
    "Professionals",
    "Technicians and Associate Professionals",
    "Clerical Support Workers",
    "Service and Sales Workers",
    "Skilled Agricultural Workers",
    "Craft and Related Trades Workers",
    "Plant and Machine Operators",
    "Elementary Occupations",
)
MSIC = {
    k: section
    for section, (a, b) in zip(
        "ABCDEFGHIJKLMNOPQRSTU",
        [
            (1, 3),
            (5, 9),
            (10, 33),
            (35, 35),
            (36, 39),
            (41, 43),
            (45, 47),
            (49, 53),
            (55, 56),
            (58, 63),
            (64, 66),
            (68, 68),
            (69, 75),
            (77, 82),
            (84, 84),
            (85, 85),
            (86, 88),
            (90, 93),
            (94, 96),
            (97, 98),
            (99, 99),
        ],
    )
    for k in range(a, b + 1)
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(block):
    return hashlib.sha256(block).hexdigest()


def ensure_output():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / ".gitignore").write_text("*\n")


def save(df, name, private=False):
    ensure_output()
    path = (PRIVATE if private else OUT) / name
    draft = path.with_suffix(".part")
    df.to_csv(draft, index=False)
    draft.replace(path)


def indices():
    # Reproduce the original development sequence using positions only. No response stratification.
    order = np.random.RandomState(RULE["split_seed"]).permutation(RULE["rows"])[
        -RULE["development_rows"] :
    ]
    fold = np.zeros(len(order), dtype=int)
    for k, (tr, va) in enumerate(
        KFold(5, shuffle=True, random_state=RULE["outer_seed"]).split(order), 1
    ):
        for pos, key in [(tr, "train_sha256"), (va, "validation_sha256")]:
            expected = RULE["folds"][str(k)][key]
            check(
                sha(",".join(map(str, order[pos])).encode()) == expected, "Archived split mismatch"
            )
        fold[va] = k
    return order, fold


def development_bytes(path=SOURCE):
    # One physical line per record in this export. Only approved development lines enter the parser.
    order, _ = indices()
    wanted = set(order)
    with Path(path).open("rb") as fh:
        header = next(fh).rstrip(b"\r\n")
        records = [line.rstrip(b"\r\n") for i, line in enumerate(fh) if i in wanted]
    check(len(records) == len(order), "Missing development records")
    return header, records


@dataclass
class Data:
    raw: pd.DataFrame
    x: pd.DataFrame
    y: np.ndarray
    weight: np.ndarray
    decile: np.ndarray
    fold: np.ndarray
    signature: str


def load():
    order, fold = indices()
    header, lines = development_bytes()
    block = b"\n".join([header, *lines])
    signature = sha(block)
    if "development_text_sha256" in RULE:
        check(
            signature == RULE["development_text_sha256"], "Development source differs from archive"
        )
    raw = pd.read_csv(io.BytesIO(block), float_precision="round_trip")
    check(raw.shape == (len(order), 15), "Unexpected data layout")
    raw.index = pd.Index(sorted(order), name="source_row_id")
    raw = raw.loc[order]
    x = raw.copy()
    for name in ("Occupation_2D", "Industry_2D", CERT, EDU):
        check(x[name].notna().all() and (x[name] % 1 == 0).all(), f"Invalid codes for {name}")
    x["Occupation_Group"] = (x.Occupation_2D.astype(int) // 10).map(dict(enumerate(OCC)))
    x["Industry_Section"] = x.Industry_2D.map(MSIC)
    x[CERT] = x[CERT].astype(int).astype(str)
    x = x[PLAN["inputs"]].copy()
    check(x.shape[1] == 10 and not x.isna().any().any(), "Bad ten-input schema")
    check(
        set(x[CERT]) == set(PLAN["certificate_codes"]) and set(x[EDU]) == {1, 2, 3, 4},
        "Education codes changed",
    )
    check((x[CERT].eq("9") == x[EDU].eq(1)).all(), "Review the redundant certificate level")
    check(
        not set(x).intersection(
            [
                TARGET,
                "Weight",
                "G14_Total_salaries_and_wages_includes_overtime",
                "Field_of_Study",
                "Citizenship",
            ]
        ),
        "Non-predictor in X",
    )
    y = raw[TARGET].to_numpy(float)
    w = raw.Weight.to_numpy(float)
    check(
        np.isfinite([y, w]).all() and min(y) > 0 and min(w) > 0,
        "Wages and weights must be positive",
    )
    decile = np.asarray(pd.qcut(y, 10, labels=False) + 1, dtype=np.uint8)
    check(sha(bytes(decile)) == RULE["decile_sha256"], "Archived evaluation strata changed")
    return Data(raw, x, y, w, decile, fold, signature)


def split(fold):
    for k in range(1, 6):
        yield k, np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def scores(data, prediction, rows=None):
    loc = slice(None) if rows is None else rows
    actual, pred = data.y[loc], np.asarray(prediction)[loc]
    weights = data.weight[loc]
    err = pred - actual
    tail = data.decile[loc] == 10
    check(np.isfinite(err).all() and len(actual) == len(pred), "Incomplete predictions")
    metrics = {
        "rows": len(err),
        "mae_rm": abs(err).mean(),
        "rmse_rm": np.sqrt(np.mean(err**2)),
        "r2": 1 - err.dot(err) / np.square(actual - actual.mean()).sum(),
        "bias_rm": err.mean(),
        "weighted_mae_rm": np.average(abs(err), weights=weights),
        "negatives": int((pred < 0).sum()),
        "d10_rows": int(tail.sum()),
        "d10_mae_rm": abs(err[tail]).mean() if tail.any() else np.nan,
        "d10_bias_rm": err[tail].mean() if tail.any() else np.nan,
    }
    return metrics
