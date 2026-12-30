"""Replay the choices on outer folds, then train and archive the development winner."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from week10_methods.data import check, load, scores, sha, split

from .controls import read, save
from .models import fit_boost, fit_linear, persist
from .protocol import BOOST, OUT, PRIVATE, partition, save_json
from .select import locked

RULE_NAME = "Joint selection rule"


def metrics(d, p, ix=None):
    ix = slice(None) if ix is None else ix
    y, w, pred = d.y[ix], d.weight[ix], np.asarray(p)[ix]
    e = pred - y
    average = np.average
    high = d.decile[ix] == 10
    return dict(
        **scores(d, p, ix),
        weighted_rmse_rm=np.sqrt(average(e**2, weights=w)),
        weighted_r2=1
        - average(e**2, weights=w) / average((y - average(y, weights=w)) ** 2, weights=w),
        weighted_bias_rm=average(e, weights=w),
        mape_pct=100 * np.mean(abs(e) / y),
        median_ae_rm=np.median(abs(e)),
        within_10_pct=100 * np.mean(abs(e) <= 0.10 * y),
        d10_severe_n=int((e[high] <= -0.30 * y[high]).sum()),
        d10_weighted_mae_rm=average(abs(e[high]), weights=w[high]),
    )


def aligned(d, name):
    t = read(name, True)
    np.testing.assert_array_equal(t.source_row_id, d.x.index)
    np.testing.assert_array_equal(t.fold, d.fold)
    return t


@lru_cache(maxsize=1)
def local():
    return load()


def modelpath(scope, arm):
    if scope == 0:
        return PRIVATE / "models" / "development.joblib"
    return PRIVATE / "models" / f"outer_{scope}_{arm}.joblib"


def signature(tag):
    files = [
        Path(__file__),
        Path(__file__).with_name("models.py"),
        Path(__file__).with_name("controls.py"),
    ]
    return sha(tag.encode() + b"".join(p.read_bytes() for p in files))


def refit(job):
    with threadpool_limits(limits=1):
        scope, arm, c, r, params, cap, run_id = job
        d = local()
        train, val = partition(d, scope)
        check(
            len(train) + len(val) == len(d.y) and not np.intersect1d(train, val).size,
            "Bad outer rows",
        )
        label = "full" if scope == 0 else f"{scope}_{arm}_cap{cap}"
        tag = PRIVATE / "fits" / (label + ".json")
        spec = dict(
            run_id=run_id, scope=scope, arm=arm, candidate=c, rounds=r, params=params, cap=cap
        )
        path = modelpath(scope, arm)
        probe = d.x.iloc[val] if scope else d.x
        if tag.exists() and cap == 2400 and path.exists():
            rec = json.loads(tag.read_text())
            check(
                rec["job"] == spec and sha(path.read_bytes()) == rec["sha256"],
                "Saved model changed",
            )
            model = joblib.load(path)
            dev = rec["max_reload_delta_rm"]
            checksum = rec["sha256"]
        else:
            model = (
                fit_boost(d, train, val, arm, params, r)
                if arm in BOOST
                else fit_linear(d, train, arm)
            )
            checksum, dev = persist(model, path, probe) if cap == 2400 else ("", 0.0)
            if cap == 2400:
                save_json(tag, dict(job=spec, sha256=checksum, max_reload_delta_rm=dev))
        p = model.predict(probe) if scope else None
        return dict(
            scope=scope,
            arm=arm,
            candidate=c,
            rounds=r,
            cap=cap,
            training_rows=len(train),
            validation_rows=len(val),
            sha256=checksum,
            max_reload_delta_rm=dev,
        ), p


def outer_jobs(spec, run_id, best, joint, caps):
    def job(k, a, c, r, cap):
        cfg = spec["parameters"][a.split("_")[0]][int(c) - 1] if a in BOOST else {}
        return (int(k), a, int(c), int(r), cfg, cap, run_id)

    final = joint.loc[0]
    yield job(0, final.arm, final.candidate, final.rounds, 2400)
    for row in best[best.arm.isin(BOOST) & best.scope.ne(0)].itertuples():
        yield job(row.scope, row.arm, row.candidate, row.rounds, 2400)
    for row in caps[caps.scope.ne(0)].itertuples():
        if (row.candidate_1200, row.rounds_1200) != (row.candidate_2400, row.rounds_2400):
            yield job(row.scope, row.arm, row.candidate_1200, row.rounds_1200, 1200)


def run(workers):
    spec, tag = locked()
    d = local()
    best = read("best_inner")
    joint = read("joint_selection").set_index("scope")
    final = joint.loc[0]
    caps = read("round_boundary")
    order = spec["candidate_order"]
    pred = aligned(d, "linear_oof")
    pred[BOOST] = np.nan
    short = pred[["source_row_id", "fold"]].copy()
    short[BOOST] = np.nan
    log = []
    jobs = list(outer_jobs(spec, signature(tag), best, joint, caps))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        calls = {pool.submit(refit, j): j for j in jobs}
        for idx, f in enumerate(as_completed(calls), 1):
            record, values = f.result()
            log.append(record)
            k, a, cap = record["scope"], record["arm"], record["cap"]
            if k:
                val = d.fold == k
                out = pred if cap == 2400 else short
                check(
                    out.loc[val, a].isna().all() and np.isfinite(values).all(),
                    "Repeated or missing prediction",
                )
                out.loc[val, a] = values
            print(idx, "/", len(calls), a, k, cap, flush=True)
    registry = pd.DataFrame(log).sort_values(["scope", "arm", "cap"])
    check(len(registry[registry.cap.eq(2400)]) == 61, "Expected 60 folds and one refit")
    save(registry, "model_registry", True)
    for row in caps[caps.scope.ne(0)].itertuples():
        if (row.candidate_1200, row.rounds_1200) == (row.candidate_2400, row.rounds_2400):
            loc = d.fold == row.scope
            short.loc[loc, row.arm] = pred.loc[loc, row.arm]
    for k, tr, va in split(d.fold):
        pred.loc[va, RULE_NAME] = pred.loc[va, joint.loc[k, "arm"]]
    check(
        np.isfinite(pred).all().all() and np.isfinite(short).all().all(), "Incomplete predictions"
    )
    save(pred, "outer_predictions", True)
    save(short, "cap1200_predictions", True)
    by_arm = []
    by_fold = []
    cap_rows = []
    for a in order + [RULE_NAME]:
        p = pred[a].to_numpy()
        by_arm.append(dict(arm=a, **metrics(d, p)))
        for k, _, v in split(d.fold):
            by_fold.append(dict(arm=a, fold=k, **metrics(d, p, v)))
        if a in BOOST:
            for k in range(6):
                v = None if k == 0 else d.fold == k
                low = metrics(d, short[a].to_numpy(), v)
                high = metrics(d, p, v)
                cap_rows.append(
                    dict(
                        arm=a,
                        fold=k,
                        mae_1200_rm=low["mae_rm"],
                        mae_2400_rm=high["mae_rm"],
                        gain_rm=low["mae_rm"] - high["mae_rm"],
                        d10_gain_rm=low["d10_mae_rm"] - high["d10_mae_rm"],
                    )
                )
    by_arm = pd.DataFrame(by_arm)
    by_fold = pd.DataFrame(by_fold)
    fixed = by_arm.loc[by_arm.arm != RULE_NAME].sort_values("mae_rm", kind="stable").copy()
    fixed["mae_rank"] = range(1, len(fixed) + 1)
    fixed["weighted_rank"] = fixed.weighted_mae_rm.rank(method="min").astype(int)
    save(fixed, "outer_scores")
    save(by_arm.loc[by_arm.arm == RULE_NAME], "rule_scores")
    save(by_fold, "fold_scores")
    save(pd.DataFrame(cap_rows), "round_check_oof")
    pair = []
    ref = by_fold[by_fold.arm.eq(final.arm)].set_index("fold")
    for a, g in by_fold.groupby("arm", sort=False):
        z = g.set_index("fold")
        for k in range(1, 6):
            pair.append(
                dict(
                    fold=k,
                    arm=a,
                    reference=final.arm,
                    **{
                        col: float(z.loc[k, col] - ref.loc[k, col])
                        for col in ["mae_rm", "rmse_rm", "weighted_mae_rm", "d10_mae_rm"]
                    },
                )
            )
    save(pd.DataFrame(pair), "paired_by_fold")
    selected = fixed.set_index("arm").loc[final.arm]
    winner = dict(
        selection_digest=tag,
        meaning="Final development refit. No evaluation on new observations.",
        selection="Lowest three-fold mean RM MAE on all development records",
        arm=final.arm,
        candidate=int(final.candidate),
        rounds=int(final.rounds),
        parameters=json.loads(final.parameters),
        inputs=spec["eligible_inputs"],
        target=spec["target"],
        development_n=len(d.y),
        training_weights=False,
        back_transform="exp"
        if final.arm in BOOST and "_log_" in final.arm
        else ("identity" if final.arm in BOOST else "See fitted predictor"),
        full_inner_mae_rm=float(final.mean_mae_rm),
        arm_outer_mae_rm=float(selected.mae_rm),
        rule_outer_mae_rm=float(by_arm.loc[by_arm.arm.eq(RULE_NAME), "mae_rm"].item()),
        artifact="private/models/development.joblib",
        sha256=sha(modelpath(0, final.arm).read_bytes()),
        holdout_evaluated=False,
    )
    save_json(OUT / "development_model.json", winner)
    save_json(
        PRIVATE / "evaluation_complete.json",
        dict(
            selection=tag,
            refits=len(jobs),
            signature=signature(tag),
            predictions_sha256=sha((PRIVATE / "outer_predictions.csv").read_bytes()),
        ),
    )
    print("Full development choice", winner["arm"], winner["rounds"])
    print(
        fixed[["arm", "mae_rm", "weighted_mae_rm", "rmse_rm", "r2", "d10_mae_rm"]]
        .head(15)
        .round(3)
        .to_string(index=False)
    )


def evaluated():
    spec, tag = locked()
    rec = json.loads((PRIVATE / "evaluation_complete.json").read_text())
    check(rec["selection"] == tag and rec["signature"] == signature(tag), "Wrong fits")
    check(
        sha((PRIVATE / "outer_predictions.csv").read_bytes()) == rec["predictions_sha256"],
        "OOF file changed",
    )
    return json.loads((OUT / "development_model.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.workers)
