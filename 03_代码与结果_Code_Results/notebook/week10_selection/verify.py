"""Independently replay the published arithmetic and every stored outer estimator."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from week10_methods.data import OUT as PREVIOUS
from week10_methods.data import check, load, sha, split

from .controls import fingerprint, read
from .engine import curve, transform
from .evaluate import RULE_NAME, aligned, evaluated, modelpath
from .protocol import (
    BOOST,
    GRID,
    LINEAR,
    OUT,
    SCOPES,
    N,
    inner_splits,
    partition,
    save_json,
)
from .select import locked


def verify_choices(d, spec):
    scores = read("inner_curves")
    check(len(scores) == 6 * 12 * 24 * 24, "Search coverage")
    check(
        not scores.duplicated(["scope", "arm", "candidate", "rounds"]).any(), "Duplicate checkpoint"
    )
    best = read("best_inner").set_index(["scope", "arm"], verify_integrity=True)
    bound = read("round_boundary").set_index(["scope", "arm"], verify_integrity=True)
    budget = read("budget_path").set_index(["scope", "arm", "draws"], verify_integrity=True)
    joint = read("joint_selection").set_index("scope", verify_integrity=True)
    controls = read("linear_inner")
    split_info = read("splits").set_index(["scope", "inner"])
    np.testing.assert_allclose(
        scores[["fold_1", "fold_2", "fold_3"]].mean(axis=1), scores.mean_mae_rm, rtol=1e-12
    )
    choices = {}
    for s in SCOPES:
        train, val = partition(d, s)
        seen = []
        for j, ti, vi in inner_splits(d, s):
            check(
                not np.intersect1d(ti, vi).size and not np.intersect1d(ti, val).size,
                "Inner overlap",
            )
            np.testing.assert_array_equal(np.sort(np.r_[ti, vi]), train)
            seen.extend(vi)
            info = split_info.loc[s, j]
            check(
                [info.train_hash, info.validation_hash, info.outer_hash]
                == [fingerprint(d, z) for z in (ti, vi, val)],
                "Fold mismatch",
            )
        np.testing.assert_array_equal(np.sort(seen), train)
        for arm in LINEAR:
            vals = controls.loc[(controls.scope == s) & (controls.arm == arm)].sort_values("inner")
            check(vals.inner.tolist() == [1, 2, 3], "Incomplete linear fold")
            choices[s, arm] = float(np.mean(vals.mae_rm.to_numpy()))
            np.testing.assert_allclose(
                choices[s, arm], best.loc[(s, arm), "mean_mae_rm"], rtol=1e-12
            )
        for arm in BOOST:
            block = scores.loc[(scores.scope == s) & (scores.arm == arm)]
            check(
                len(block) == N * len(GRID)
                and sorted(block.rounds.unique()) == GRID
                and sorted(block.candidate.unique()) == list(range(1, N + 1)),
                "Grid altered",
            )
            # Independent tuple minimum, using the full-precision per-fold fields.
            rows = [
                ((a + b + c) / 3.0, r, n)
                for a, b, c, r, n in zip(
                    block.fold_1, block.fold_2, block.fold_3, block.rounds, block.candidate
                )
            ]
            w = min(rows)
            row = best.loc[s, arm]
            np.testing.assert_allclose(w, [row.mean_mae_rm, row.rounds, row.candidate], rtol=1e-12)
            check(
                json.loads(row.parameters) == spec["parameters"][arm.split("_")[0]][int(w[2]) - 1],
                "Parameters differ",
            )
            choices[s, arm] = w[0]
            small = min(v for v in rows if v[1] <= 1200)
            short = bound.loc[s, arm]
            np.testing.assert_allclose(
                small, [short.mean_mae_rm_1200, short.rounds_1200, short.candidate_1200], rtol=1e-12
            )
            for limit in [6, 12, 18, 24]:
                a = budget.loc[s, arm, limit]
                np.testing.assert_allclose(
                    min(v for v in rows if v[2] <= limit),
                    [a.mean_mae_rm, a.rounds, a.candidate],
                    rtol=1e-12,
                )
        winner = min(spec["candidate_order"], key=lambda arm: choices[s, arm])
        check(winner == joint.loc[s, "arm"], "Winner differs")
        for key in ["arm", "candidate", "rounds", "mean_mae_rm", "parameters"]:
            expected = winner if key == "arm" else best.loc[(s, winner), key]
            check(joint.loc[s, key] == expected, "Choice details differ")
    return joint, best


def check_scores(d, p, rec, mask=None):
    if mask is None:
        mask = np.ones(len(d.y), bool)
    y, w, values = d.y[mask], d.weight[mask], p[mask]
    high = d.decile[mask] == 10
    err = values - y
    for weight, prefix in [(None, ""), (w, "weighted_")]:
        expected = [
            mean_absolute_error(y, values, sample_weight=weight),
            np.sqrt(mean_squared_error(y, values, sample_weight=weight)),
            r2_score(y, values, sample_weight=weight),
            np.average(err, weights=weight),
        ]
        observed = [rec[prefix + key] for key in ["mae_rm", "rmse_rm", "r2", "bias_rm"]]
        np.testing.assert_allclose(expected, observed, atol=1e-8, rtol=1e-10)
    np.testing.assert_allclose(
        [rec.d10_mae_rm, rec.d10_bias_rm, rec.mape_pct, rec.within_10_pct],
        [
            abs(err[high]).mean(),
            err[high].mean(),
            100 * (abs(err) / y).mean(),
            100 * (abs(err) <= 0.1 * y).mean(),
        ],
    )
    check(rec.rows == mask.sum() and rec.d10_rows == high.sum(), "Denominator mismatch")


def replay(d, choice, joint, best):
    pred = aligned(d, "outer_predictions")
    cap = aligned(d, "cap1200_predictions")
    estimates = pd.concat([read("outer_scores"), read("rule_scores")]).set_index(
        "arm", verify_integrity=True
    )
    folds = read("fold_scores").set_index(["arm", "fold"], verify_integrity=True)
    registry = read("model_registry", True).set_index(
        ["scope", "arm", "cap"], verify_integrity=True
    )
    check(set(estimates.index) == set([*BOOST, *LINEAR, RULE_NAME]), "Arms differ")
    gap = 0.0
    for arm in estimates.index:
        p = pred[arm].to_numpy()
        check_scores(d, p, estimates.loc[arm])
        for k, tr, va in split(d.fold):
            check_scores(d, p, folds.loc[arm, k], d.fold == k)
            if arm == RULE_NAME:
                np.testing.assert_array_equal(p[va], pred.loc[va, joint.loc[k, "arm"]])
            if arm in BOOST:
                meta = registry.loc[(k, arm, 2400)]
                b = best.loc[k, arm]
                check(
                    (int(meta.candidate), int(meta.rounds)) == (int(b.candidate), int(b.rounds)),
                    "Refit settings differ",
                )
                path = modelpath(k, arm)
                check(sha(path.read_bytes()) == meta.sha256, "Fold digest mismatch")
                model = joblib.load(path)
                replayed = model.predict(d.x.iloc[va])
                np.testing.assert_allclose(replayed, p[va], rtol=1e-8, atol=1e-6)
                gap = max(gap, float(np.max(abs(replayed - p[va]))))
    for r in read("round_check_oof").itertuples():
        mask = d.fold == r.fold if r.fold else np.ones(len(d.y), bool)
        e = [mean_absolute_error(d.y[mask], a.loc[mask, r.arm]) for a in (cap, pred)]
        np.testing.assert_allclose(
            [*e, e[0] - e[1]], [r.mae_1200_rm, r.mae_2400_rm, r.gain_rm], atol=1e-8
        )
    check(
        not choice["holdout_evaluated"] and joint.loc[0, "arm"] == choice["arm"],
        "Deployment mismatch",
    )
    path = modelpath(0, choice["arm"])
    check(
        sha(path.read_bytes())
        == choice["sha256"]
        == registry.loc[(0, choice["arm"], 2400), "sha256"],
        "Development model digest mismatch",
    )
    fitted = joblib.load(path)
    check(
        fitted.arm == choice["arm"] and np.isfinite(fitted.predict(d.x.iloc[:17])).all(),
        "Model replay failed",
    )
    return gap, estimates


def historical(estimates):
    path = PREVIOUS / "linear_scores.csv"
    if not path.exists():
        return 0
    prior = pd.read_csv(path).query("scheme=='original'").set_index("model")
    cols = ["mae_rm", "rmse_rm", "weighted_mae_rm", "d10_mae_rm"]
    np.testing.assert_allclose(
        prior.loc[LINEAR, cols], estimates.loc[LINEAR, cols], atol=1e-6, rtol=1e-8
    )
    return len(LINEAR)


def checks(d, choice, estimates):
    arm = choice["arm"]
    base = aligned(d, "outer_predictions")[arm].to_numpy()
    other = aligned(d, "sensitivity_predictions")
    for _, r in read("weight_training").iterrows():
        p = base if r.training == "equal" else other.survey.to_numpy()
        check_scores(d, p, r, None if not r.fold else d.fold == r.fold)
    for _, r in read("grouped_sensitivity").query("cohort=='All'").iterrows():
        check_scores(d, other[r.scheme].to_numpy(), r)
    for stem in ["decile_errors", "predicted_decile_errors"]:
        t = read(stem)
        check(len(t) == 10 and t.rows.sum() == len(d.y), "Decile mismatch")
        np.testing.assert_allclose(
            np.average(t.mae_rm, weights=t.rows), estimates.loc[arm, "mae_rm"]
        )
    for _, t in read("subgroups_all", True).groupby("dimension"):
        check(t.rows.sum() == len(d.y), "Missing subgroup")
        np.testing.assert_allclose(
            np.average(t.mae_rm, weights=t.rows), estimates.loc[arm, "mae_rm"]
        )
    pairs = read("matched_pairs", True)
    idx = pairs[["case_pos", "control_pos"]].to_numpy()
    check(np.unique(idx).size == idx.size and (d.decile[idx] == 10).all(), "Pair coverage")
    check((d.fold[idx[:, 0]] == d.fold[idx[:, 1]]).all(), "Cross-fold pair")
    pay = d.y[idx]
    check((pay.max(axis=1) / pay.min(axis=1) <= 1.05 + 1e-8).all(), "Unmatched wage")
    gap = (base[idx] - pay) / pay
    check(
        (gap[:, 0] <= -0.3).all() and (np.abs(gap[:, 1]) <= 0.1).all(),
        "Wrong severe/accurate groups",
    )
    pair_sum = read("shap_pairs").query("unit=='RM'").mean_gap.sum()
    np.testing.assert_allclose(
        pair_sum, np.mean(base[idx[:, 0]] - base[idx[:, 1]]), rtol=1e-6, atol=1e-5
    )
    raw = read("shap_records", True).query("unit=='RM'")
    np.testing.assert_allclose(raw.value, base[raw.pos], rtol=1e-6, atol=1e-6)
    check(raw["sample"].sum() == 600 and (raw["sample"] & raw.d10).sum() == 60, "Sampling mismatch")
    return len(pairs)


def curve_checks(d, spec):
    # One pre-specified trajectory per library on an inner split, no additional settings.
    t = read("inner_curves").query("scope==1 and candidate==1")
    _, tr, va = next(inner_splits(d, 1))
    for arm in ["CatBoost_log_L1", "XGBoost_raw_L1", "LightGBM_log_L2"]:
        family = arm.split("_")[0]
        a, b, _ = transform(d.x, tr, va, family)
        observed = curve(a, b, d.y[tr], d.y[va], arm, spec["parameters"][family][0])
        stored = t[t.arm == arm].sort_values("rounds").fold_1
        np.testing.assert_allclose(observed, stored, atol=1e-6, rtol=1e-8)
        print("Reproduced", arm, "24 checkpoints")


def run():
    spec, tag = locked()
    choice = evaluated()
    d = load()
    joint, best = verify_choices(d, spec)
    gap, estimates = replay(d, choice, joint, best)
    n = historical(estimates)
    pairs = checks(d, choice, estimates)
    curve_checks(d, spec)
    audit = dict(
        holdout_evaluated=False,
        selection_digest=tag,
        development_rows=len(d.y),
        outer_models_reloaded=60,
        max_abs_reload_error_rm=gap,
        development_model_reloaded=True,
        prior_linear_rows_reconciled=n,
        individual_arms=len(estimates) - 1,
        independently_checked_choices=len(joint),
        trajectory_replays=3,
        validated_high_income_pairs=pairs,
        outer_coverage_per_arm=1,
    )
    save_json(OUT / "verification.json", audit)
    print(audit)


if __name__ == "__main__":
    run()
