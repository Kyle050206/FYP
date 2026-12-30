"""Run the same linear comparators inside every training partition and verify split integrity."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from week10_methods.data import check, load, sha
from week10_methods.linear import MODELS, fit_fold

from .protocol import (
    LINEAR,
    OUT,
    PRIVATE,
    SCOPES,
    atomic_text,
    freeze,
    inner_splits,
    partition,
    save_json,
)


def save(table, stem, private=False):
    file = (PRIVATE if private else OUT) / (stem + ".csv")
    atomic_text(file, table.to_csv(index=False, lineterminator="\n"))


def read(stem, private=False):
    return pd.read_csv(
        (PRIVATE if private else OUT) / (stem + ".csv"), float_precision="round_trip"
    )


def fingerprint(d, rows):
    return sha(",".join(map(str, d.x.index[rows])).encode())


def run():
    spec, digest = freeze()
    d = load()
    check(MODELS == LINEAR, "Linear controls changed.")
    parts = []
    for family, slate in spec["parameters"].items():
        for i, cfg in enumerate(slate, 1):
            parts.append(dict(family=family, draw=i, parameters=json.dumps(cfg, sort_keys=True)))
    save(pd.DataFrame(parts), "candidates")
    detail = []
    metrics = []
    linear_oof = pd.DataFrame({"source_row_id": d.x.index, "fold": d.fold})
    for name in LINEAR:
        linear_oof[name] = np.nan
    with threadpool_limits(limits=1):
        for scope in SCOPES:
            train, val = partition(d, scope)
            if scope:
                fitted, _, _ = fit_fold(d, train, val, None)
                for arm in LINEAR:
                    linear_oof.loc[val, arm] = fitted[arm]
            covered = np.zeros(len(d.y), int)
            for j, t, v in inner_splits(d, scope):
                check(
                    not np.intersect1d(t, v).size and not np.intersect1d(np.r_[t, v], val).size,
                    "Inner split overlap",
                )
                np.testing.assert_array_equal(np.sort(np.r_[t, v]), train)
                covered[v] += 1
                fitted, meta, _ = fit_fold(d, t, v, None)
                for arm in LINEAR:
                    metrics.append(
                        dict(
                            scope=scope, inner=j, arm=arm, mae_rm=np.mean(abs(fitted[arm] - d.y[v]))
                        )
                    )
                detail.append(
                    dict(
                        scope=scope,
                        inner=j,
                        train_n=len(t),
                        validation_n=len(v),
                        outer_n=len(val),
                        train_hash=fingerprint(d, t),
                        validation_hash=fingerprint(d, v),
                        outer_hash=fingerprint(d, val),
                        columns=meta["columns"],
                        rank=meta["rank"],
                    )
                )
            check((covered[train] == 1).all() and (covered[val] == 0).all(), "Coverage error")
            print("Verified linear controls and fold separation", scope, flush=True)
    check(np.isfinite(linear_oof[LINEAR]).all().all(), "Missing predictions")
    save(linear_oof, "linear_oof", True)
    save(pd.DataFrame(detail), "splits")
    save(pd.DataFrame(metrics), "linear_inner")
    save_json(
        PRIVATE / "controls_complete.json",
        dict(protocol=digest, fold_choices=len(metrics), code=sha(Path(__file__).read_bytes())),
    )


if __name__ == "__main__":
    run()
