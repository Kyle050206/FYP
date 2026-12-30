"""Trace the repeated records, then vary the split with all rows and settings held fixed."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .data import (
    CERT,
    OUT,
    PLAN,
    RULE,
    SEED,
    TARGET,
    check,
    development_bytes,
    load,
    save,
    scores,
    split,
)

G14 = "G14_Total_salaries_and_wages_includes_overtime"


def keys(data):
    r, x = data.raw, data.x
    return {
        "all_15": r,
        "all_except_weight": r.drop(columns="Weight"),
        "nonpay_13": r.drop(columns=[TARGET, G14]),
        "nonpay_no_weight_12": r.drop(columns=[TARGET, G14, "Weight"]),
        "F0_9": x.drop(columns=CERT),
        "F1_10": x,
        "F1_plus_G8": x.assign(G8=data.y),
    }


def groups(table):
    return table.groupby(list(table), dropna=False, sort=False).ngroup().to_numpy()


def coassign(labels, fold):
    # Keep the modal original fold of each group. Lowest fold breaks ties as in the prior check.
    membership = pd.crosstab(labels, fold)
    return membership.idxmax(axis=1).loc[labels].to_numpy()


def matched(labels, fold):
    count = pd.Series(fold).groupby(labels).transform("nunique")
    return (count > 1).to_numpy()


def schemas(data):
    tables = keys(data)
    return {
        "original": data.fold,
        "exact_15": coassign(groups(tables["all_15"]), data.fold),
        "nonpay_13": coassign(groups(tables["nonpay_13"]), data.fold),
    }


def audit(data, copies=()):
    tables = keys(data)
    exact = groups(data.raw)
    distinct = np.bincount(exact)
    check(len(exact) == len(data.y), "Incomplete groups")
    # Compare all original bytes before type conversion, ignoring only line endings.
    header, lines = development_bytes()
    check(len(set(lines)) == len(distinct), "Parsed equality differs from literal records")
    source_rows = []
    for i, path in enumerate([None, *copies]):
        h, body = (header, lines) if path is None else development_bytes(path)
        source_rows.append(
            {
                "copy": "project" if i == 0 else f"copy_{i}",
                "development_rows": len(body),
                "distinct_lines": len(set(body)),
                "identical_and_in_order": h == header and body == lines,
            }
        )
    check(all(row["identical_and_in_order"] for row in source_rows), "Source versions disagree")
    if len(source_rows) > 1 or not (OUT / "source_check.csv").exists():
        save(pd.DataFrame(source_rows), "source_check.csv")
    counts = []
    for name, t in tables.items():
        g = groups(t)
        size = np.bincount(g)
        cross = matched(g, data.fold)
        wage_count = pd.Series(data.y).groupby(g).nunique()
        counts.append(
            {
                "key": name,
                "distinct": len(size),
                "repeated_groups": int((size > 1).sum()),
                "rows_in_repeated_groups": int(size[size > 1].sum()),
                "excess": len(t) - len(size),
                "cross_fold_groups": len(np.unique(g[cross])),
                "cross_fold_rows": int(cross.sum()),
                "groups_with_multiple_wages": int((wage_count > 1).sum()),
            }
        )
    save(pd.DataFrame(counts), "duplicate_definitions.csv")
    audit_rows = pd.DataFrame({"g": exact, "pos": data.raw.index, "f": data.fold})
    spans = audit_rows.groupby("g").agg(
        rows=("pos", "size"), lo=("pos", "min"), hi=("pos", "max"), folds=("f", "nunique")
    )
    spans = spans.loc[spans.rows > 1].copy()
    spans["consecutive"] = spans.hi - spans.lo + 1 == spans.rows
    spans["cross"] = spans.folds > 1
    out = (
        spans.groupby("rows")
        .agg(
            groups=("folds", "size"),
            cross_fold_groups=("cross", "sum"),
            consecutive_groups=("consecutive", "sum"),
        )
        .reset_index()
    )
    save(out.rename(columns={"rows": "multiplicity"}), "repeat_sizes.csv")
    check(len(spans) == 136 and int(matched(exact, data.fold).sum()) == 237, "Archive mismatch")
    detail = []
    for scheme, fold in schemas(data).items():
        group = groups(tables["nonpay_13"]) if scheme == "nonpay_13" else exact
        for k, tr, va in split(fold):
            cross = np.isin(exact[va], exact[tr]).sum()
            # Verify the same grouping rule on each outer training partition, without tuning.
            inner = np.zeros(len(tr), int)
            for j, (_, v) in enumerate(
                KFold(3, shuffle=True, random_state=RULE["inner_seed"]).split(tr), 1
            ):
                inner[v] = j
            if scheme != "original":
                inner = coassign(group[tr], inner)
                check(not matched(group[tr], inner).any() and cross == 0, "Group separation failed")
            detail.append(
                {
                    "scheme": scheme,
                    "fold": k,
                    "train_rows": len(tr),
                    "validation_rows": len(va),
                    "reassigned": int((data.fold[va] != k).sum()),
                    "exact_matches": int(cross),
                    "nonpay_matches": int(
                        np.isin(
                            groups(tables["nonpay_13"])[va], groups(tables["nonpay_13"])[tr]
                        ).sum()
                    ),
                    "inner_exact_matches": int(matched(exact[tr], inner).sum()),
                }
            )
        check(len(np.unique(fold)) == 5, "Missing outer fold")
    save(pd.DataFrame(detail), "split_checks.csv")
    print(pd.DataFrame(counts).to_string(index=False), flush=True)
    print(pd.DataFrame(detail).groupby("scheme").sum().to_string(), flush=True)


def cat_frame(x):
    x = x.copy()
    cats = [c for c in PLAN["categorical"] if c in x]
    for c in cats:
        x[c] = x[c].astype(str)
    return x, cats


def cat_predict(x, y, tr, va, params, log=True, loss="MAE"):
    from catboost import CatBoostRegressor

    frame, cats = cat_frame(x)
    model = CatBoostRegressor(
        **params,
        loss_function=loss,
        random_seed=SEED,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(frame.iloc[tr], np.log(y[tr]) if log else y[tr], cat_features=cats)
    pred = model.predict(frame.iloc[va], thread_count=1)
    return np.exp(pred) if log else pred


def sensitivity(data, workers=2):
    # The same fixed F0 settings in all 15 fits. This is a split sensitivity only.
    groupings = schemas(data)
    preds = {key: np.full(len(data.y), np.nan) for key in groupings}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(cat_predict, data.x, data.y, tr, va, RULE["fixed_log_absolute"]): (
                name,
                k,
                va,
            )
            for name, fold in groupings.items()
            for k, tr, va in split(fold)
        }
        for job in as_completed(tasks):
            name, k, va = tasks[job]
            preds[name][va] = job.result()
            print("CatBoost, fixed F1", name, k, flush=True)
    cross = matched(groups(data.raw), data.fold)
    records = []
    for name, p in preds.items():
        for stratum, rows in [
            ("All", None),
            ("Original cross-fold matches", cross),
            ("Other records", ~cross),
        ]:
            records.append(dict(scheme=name, group=stratum, **scores(data, p, rows)))
    save(pd.DataFrame(records), "duplicate_catboost.csv")
    save(
        pd.DataFrame(dict(source_row_id=data.x.index, **preds)),
        "duplicate_catboost_oof.csv",
        private=True,
    )
    print(
        pd.DataFrame(records)[["scheme", "group", "rows", "mae_rm", "rmse_rm"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", nargs="*", default=[], type=Path, help="Other copies of the same source CSV"
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    d = load()
    audit(d, args.compare)
    if not args.audit_only:
        sensitivity(d, args.workers)
