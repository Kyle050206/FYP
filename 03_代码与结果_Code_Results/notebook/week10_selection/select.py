"""Choose a candidate and number of trees using training-side information only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from week10_methods.data import check, sha

from .controls import read, save
from .protocol import BOOST, GRID, LINEAR, OUT, PRIVATE, SCOPES, N, freeze, save_json
from .search import complete, location


def collect(digest):
    rows = []
    for scope in SCOPES:
        for arm in BOOST:
            for c in range(1, N + 1):
                curves = []
                elapsed = 0
                for inner in range(1, 4):
                    job = (scope, inner, arm, c)
                    check(complete(job, digest), f"Missing {job}")
                    rec = json.loads(location(job).read_text())
                    elapsed += rec["seconds"]
                    curves.append(rec["mae"])
                for rounds, values in zip(GRID, np.asarray(curves).T):
                    rows.append((scope, arm, c, rounds, *values, float(values.mean()), elapsed))
    table = pd.DataFrame(
        rows,
        columns=[
            "scope",
            "arm",
            "candidate",
            "rounds",
            "fold_1",
            "fold_2",
            "fold_3",
            "mean_mae_rm",
            "three_fit_seconds",
        ],
    )
    check(len(table) == len(SCOPES) * len(BOOST) * N * len(GRID), "Search size mismatch")
    check(not table.duplicated(["scope", "arm", "candidate", "rounds"]).any(), "Duplicate score")
    return table


def linear_controls():
    lin = read("linear_inner").pivot(index=["scope", "arm"], columns="inner", values="mae_rm")
    lin.columns = ["fold_1", "fold_2", "fold_3"]
    lin["mean_mae_rm"] = lin.mean(axis=1)
    lin["candidate"] = 0
    lin["rounds"] = 0
    lin["three_fit_seconds"] = 0.0
    check(
        len(lin) == len(SCOPES) * len(LINEAR) and np.isfinite(lin.values).all(),
        "Missing linear controls",
    )
    return lin.reset_index()


def rank(table, order):
    lookup = {arm: n for n, arm in enumerate(order)}
    t = table.copy()
    t["tie_order"] = t.arm.map(lookup)
    check(t.tie_order.notna().all(), "Unknown arm")
    t = t.sort_values(["scope", "mean_mae_rm", "tie_order", "rounds", "candidate"])
    return t.drop_duplicates(["scope", "arm"]).drop(columns="tie_order").reset_index(drop=True)


def select():
    spec, digest = freeze()
    for tag in ["controls", "search"]:
        marker = json.loads((PRIVATE / f"{tag}_complete.json").read_text())
        check(marker["protocol"] == digest, "Protocol differs")
        if tag == "controls":
            check(
                marker["code"] == sha(Path(__file__).with_name("controls.py").read_bytes())
                and marker["fold_choices"] == len(SCOPES) * len(LINEAR) * 3,
                "Linear comparison changed",
            )
        else:
            check(
                marker["trajectories"] == len(SCOPES) * 3 * len(BOOST) * N
                and marker["checkpoints"] == len(GRID),
                "Search count differs",
            )
    curves = collect(digest)
    controls = linear_controls()
    choices = pd.concat([curves, controls], ignore_index=True)
    order = spec["candidate_order"]
    best = rank(choices, order)
    best["rank"] = best.groupby("scope").cumcount() + 1
    best["parameters"] = [
        json.dumps(spec["parameters"][arm.split("_")[0]][int(c) - 1], sort_keys=True)
        if arm in BOOST
        else "{}"
        for arm, c in zip(best.arm, best.candidate)
    ]
    check(best.groupby("scope").size().eq(len(order)).all(), "A method was skipped")
    joint = best.loc[best["rank"] == 1].copy()
    check(len(joint) == len(SCOPES), "Expected exactly one selection per scope")
    budget = pd.concat(
        [rank(curves.loc[curves.candidate.le(n)], order).assign(draws=n) for n in (6, 12, 18, 24)],
        ignore_index=True,
    )
    short = rank(curves.loc[curves.rounds.le(1200)], order)
    boundary = short.merge(
        best[best.arm.isin(BOOST)], on=["scope", "arm"], suffixes=("_1200", "_2400"), validate="1:1"
    )
    boundary["inner_gain_rm"] = boundary.mean_mae_rm_1200 - boundary.mean_mae_rm_2400
    check(boundary.inner_gain_rm.min() >= -1e-10, "Invalid nested cap comparison")
    save(curves, "inner_curves")
    save(best, "best_inner")
    save(joint, "joint_selection")
    save(budget, "budget_path")
    save(
        boundary[
            [
                "scope",
                "arm",
                "candidate_1200",
                "rounds_1200",
                "mean_mae_rm_1200",
                "candidate_2400",
                "rounds_2400",
                "mean_mae_rm_2400",
                "inner_gain_rm",
            ]
        ],
        "round_boundary",
    )
    verdict = {
        "protocol": digest,
        "selection_code": sha(Path(__file__).read_bytes()),
        "outer_scores_used": False,
        "inner_fits_outer": 5 * 12 * N * 3,
        "inner_fits_full": 12 * N * 3,
        "tables": {
            stem: sha((OUT / (stem + ".csv")).read_bytes())
            for stem in [
                "joint_selection",
                "best_inner",
                "round_boundary",
                "inner_curves",
                "budget_path",
                "linear_inner",
            ]
        },
    }
    save_json(OUT / "selection_lock.json", verdict)
    print(
        joint[["scope", "arm", "candidate", "rounds", "mean_mae_rm"]].to_string(index=False),
        flush=True,
    )
    return verdict


def locked():
    spec, digest = freeze()
    file = OUT / "selection_lock.json"
    record = json.loads(file.read_text())
    check(
        record["protocol"] == digest
        and record["selection_code"] == sha(Path(__file__).read_bytes()),
        "Incorrect selection record",
    )
    for stem, expected in record["tables"].items():
        check(sha((OUT / (stem + ".csv")).read_bytes()) == expected, "Selected settings changed")
    return spec, sha(file.read_bytes())


if __name__ == "__main__":
    select()
