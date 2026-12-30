"""Describe the chosen arm's own outer predictions. Group labels follow Week 9."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from week10_methods.data import check, load

from .controls import save
from .evaluate import aligned, evaluated

STATES = dict(
    enumerate(
        (
            "Johor",
            "Kedah",
            "Kelantan",
            "Melaka",
            "Negeri Sembilan",
            "Pahang",
            "Pulau Pinang",
            "Perak",
            "Perlis",
            "Selangor",
            "Terengganu",
            "Sabah",
            "Sarawak",
            "Kuala Lumpur",
            "Labuan",
            "Putrajaya",
        ),
        start=1,
    )
)
MSIC = {
    "A": "Agriculture, forestry and fishing",
    "B": "Mining and quarrying",
    "C": "Manufacturing",
    "D": "Electricity and gas supply",
    "E": "Water, sewerage and waste management",
    "F": "Construction",
    "G": "Wholesale and retail trade, vehicle repair",
    "H": "Transportation and storage",
    "I": "Accommodation and food services",
    "J": "Information and communication",
    "K": "Finance and insurance",
    "L": "Real estate",
    "M": "Professional, scientific and technical",
    "N": "Administrative and support services",
    "O": "Public administration and defence",
    "P": "Education",
    "Q": "Health and social work",
    "R": "Arts, entertainment and recreation",
    "S": "Other services",
    "T": "Households as employers",
    "U": "Extraterritorial organisations",
}


DIM = ["State", "Residence", "Sex", "Ethnic group", "Industry", "Occupation"]


def labels(d):
    out = pd.DataFrame(
        {
            "State": d.x.State.map(STATES),
            "Residence": d.x.Strata.map({1: "Urban", 2: "Rural"}),
            "Sex": d.x.Sex.map({1: "Male", 2: "Female"}),
            "Ethnic group": d.x.Ethnic_Group.map(
                {1: "Bumiputera", 2: "Chinese", 3: "Indian", 4: "Other ethnic groups"}
            ),
            "Industry": d.x.Industry_Section.map(
                {c: c + " · " + label for c, label in MSIC.items()}
            ),
            "Occupation": d.x.Occupation_Group,
        }
    )
    check(not out.isna().any().any(), "Unlabelled groups")
    return out.reset_index()


def detail(d, p):
    t = labels(d)
    t["pos"] = np.arange(len(d.y))
    t["fold"] = d.fold
    t["actual"] = d.y
    t["forecast"] = p
    t["weight"] = d.weight
    t["decile"] = d.decile
    # Rank ties by source identifier without using true salary to break predicted ties.
    order = np.lexsort((d.x.index.to_numpy(), p))
    ranks = np.empty(len(order), int)
    ranks[order] = np.arange(len(p))
    t["predicted_decile"] = 1 + 10 * ranks // len(ranks)
    t["top1"] = False
    top = np.lexsort((d.x.index.to_numpy(), -d.y))
    t.loc[top[: int(np.ceil(len(t) * 0.01))], "top1"] = True
    t["e"] = p - d.y
    t["ae"] = abs(t.e)
    t["relative"] = t.e / d.y
    t["severe"] = t.relative.le(-0.30)
    t["close"] = abs(t.relative).le(0.10)
    return t


def describe(g):
    w = g.weight
    return dict(
        rows=len(g),
        actual_mean_rm=g.actual.mean(),
        prediction_mean_rm=g.forecast.mean(),
        mae_rm=g.ae.mean(),
        rmse_rm=np.sqrt((g.e**2).mean()),
        bias_rm=g.e.mean(),
        weighted_mae_rm=np.average(g.ae, weights=w),
        weighted_rmse_rm=np.sqrt(np.average(g.e**2, weights=w)),
        weighted_bias_rm=np.average(g.e, weights=w),
        median_relative_error_pct=g.relative.median() * 100,
        mean_absolute_relative_pct=abs(g.relative).mean() * 100,
        within_10_pct=g.close.mean() * 100,
        severe_n=int(g.severe.sum()),
        severe_pct=g.severe.mean() * 100,
        weighted_severe_pct=100 * np.average(g.severe, weights=w),
    )


def grouped(t, key):
    detail = []
    for level, g in t.groupby(key, observed=True, sort=True):
        detail.append(
            dict(
                dimension=key,
                group=level,
                share_pct=100 * len(g) / len(t),
                weighted_share_pct=100 * g.weight.sum() / t.weight.sum(),
                **describe(g),
            )
        )
    df = pd.DataFrame(detail)
    np.testing.assert_allclose(np.average(df.mae_rm, weights=df.rows), t.ae.mean())
    np.testing.assert_allclose(
        np.average(df.weighted_mae_rm, weights=df.weighted_share_pct),
        np.average(t.ae, weights=t.weight),
    )
    return df


def weighting(t):
    # Move state shares first, then reweight within each state. The order affects attribution.
    states = grouped(t, "State")
    dp = (states.weighted_share_pct - states.share_pct) / 100
    states["composition_rm"] = dp * states.mae_rm
    states["centered_composition_rm"] = dp * (states.mae_rm - t.ae.mean())
    states["within_state_rm"] = (
        states.weighted_share_pct / 100 * (states.weighted_mae_rm - states.mae_rm)
    )
    for col in ["composition_rm", "centered_composition_rm"]:
        np.testing.assert_allclose(
            states[col].sum() + states.within_state_rm.sum(),
            np.average(t.ae, weights=t.weight) - t.ae.mean(),
            atol=1e-8,
        )
    save(states, "survey_decomposition")


def match(t):
    # Within one fold and actual D10, maximise count then minimise total absolute log wage gap.
    # Case and control wages may differ by a factor of at most 1.05, without replacement.
    results = []
    tally = []
    high = t.loc[t.decile.eq(10)].sort_values("source_row_id")
    for fold, g in high.groupby("fold"):
        case = g.loc[g.severe]
        ctrl = g.loc[g.close]
        gap = abs(np.log(case.actual.to_numpy())[:, None] - np.log(ctrl.actual.to_numpy()))
        allowed = gap <= np.log(1.05)
        i, j = linear_sum_assignment(np.where(allowed, gap, len(g) + 1.0))
        i, j = i[allowed[i, j]], j[allowed[i, j]]
        block = pd.DataFrame(
            {
                "fold": fold,
                "case_pos": case.pos.to_numpy()[i],
                "control_pos": ctrl.pos.to_numpy()[j],
                "gap_pct": np.expm1(gap[i, j]) * 100,
            }
        )
        results.append(block)
        tally.append(
            dict(
                fold=fold,
                high_n=len(g),
                severe_n=len(case),
                close_n=len(ctrl),
                pairs=len(i),
                median_gap_pct=block.gap_pct.median(),
            )
        )
    pairs = pd.concat(results, ignore_index=True)
    pos = pairs[["case_pos", "control_pos"]].to_numpy().ravel()
    check(len(np.unique(pos)) == 2 * len(pairs) and len(pairs) > 0, "Invalid or empty match")
    check(pairs.gap_pct.max() < 5 + 1e-8, "Caliper failure")
    for key, name in [("case_pos", "case"), ("control_pos", "control")]:
        part = t.loc[pairs[key]]
        np.testing.assert_array_equal(pairs.fold, part.fold)
        for c in ["source_row_id", "forecast", "actual", "Industry", "Occupation"]:
            pairs[name + "_" + c] = part[c].to_numpy()
    save(pairs, "matched_pairs", True)
    save(pd.DataFrame(tally), "pair_counts")
    return pairs


def diagnosis(t):
    high = t.decile.eq(10)
    found = t.predicted_decile.eq(10)
    severe = t.severe & high
    threshold = t.loc[found, "forecast"].min()
    rows = []
    for label, mask in [
        ("All", np.ones(len(t), bool)),
        ("Actual D10", high),
        ("Predicted D10", found),
        ("Both D10", high & found),
        ("Missed D10", high & ~found),
        ("Only predicted D10", ~high & found),
        ("Top 1% by actual", t.top1),
        ("Remaining 99%", ~t.top1),
    ]:
        g = t.loc[mask]
        rows.append(
            dict(
                cohort=label,
                **describe(g),
                squared_share_pct=100 * g.e.pow(2).sum() / t.e.pow(2).sum(),
                abs_share_pct=100 * g.ae.sum() / t.ae.sum(),
                severe_d10_share_pct=100 * (g.decile.eq(10) & g.severe).sum() / severe.sum(),
                prediction_cut_ties=int(t.forecast.eq(threshold).sum()),
                ties_above_cut_inclusive=int(t.forecast.eq(threshold).loc[found].sum()),
            )
        )
    save(pd.DataFrame(rows), "high_wage")
    detail = pd.DataFrame(
        [
            dict(industry=i, occupation=o, **describe(g))
            for (i, o), g in t.loc[high].groupby(["Industry", "Occupation"])
        ]
    )
    check(
        detail.rows.sum() == high.sum() and detail.severe_n.sum() == severe.sum(),
        "D10 counts disagree",
    )
    save(detail, "industry_occupation_all", True)
    save(
        detail.loc[detail.rows.ge(20)].sort_values("severe_n", ascending=False),
        "industry_occupation_n20",
    )


def run():
    name = evaluated()["arm"]
    d = load()
    t = detail(d, aligned(d, "outer_predictions")[name].to_numpy())
    for key in ["decile", "predicted_decile"]:
        save(grouped(t, key), key + "_errors")
    groups = pd.concat([grouped(t, k) for k in DIM], ignore_index=True)
    save(groups, "subgroups_all", True)
    # Keep tiny cells local, including any single-record summaries.
    save(groups.loc[groups.rows.ge(20)], "subgroups_n20")
    weighting(t)
    diagnosis(t)
    pairs = match(t)
    print(
        name,
        "high-wage severe/accurate pairs within 5%:",
        len(pairs),
        "median pay gap (%):",
        pairs.gap_pct.median(),
    )


if __name__ == "__main__":
    run()
