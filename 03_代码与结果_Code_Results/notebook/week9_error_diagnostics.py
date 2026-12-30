"""Development-set diagnostics for the second part of the Week 9 feedback."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import week8_catboost_loss_experiment as week8
from week9_smearing_replay import CACHE, PROJECT, RESULTS, WEEK7


FITS = {
    ("CatBoost", "Original G8", "RMSE"): "CatBoost · G8 · Squared",
    ("CatBoost", "Original G8", "MAE"): "CatBoost · G8 · Absolute",
    ("CatBoost", "ln(G8)", "RMSE"): "CatBoost · ln(G8) · Squared",
    ("CatBoost", "ln(G8)", "MAE"): "CatBoost · ln(G8) · Absolute",
    ("XGBoost", "ln(G8)", "RMSE"): "XGBoost · ln(G8) · Squared",
}
LOG_SQUARED = FITS["CatBoost", "ln(G8)", "RMSE"]
LOG_ABSOLUTE = FITS["CatBoost", "ln(G8)", "MAE"]
SMEARING = ("Direct exp", "Global Duan", "Conditional smearing")
DIMENSIONS = ("State", "Residence", "Sex", "Ethnic group", "Industry", "Occupation")
CATBOOST_ARCHIVE = PROJECT / "results/week8/catboost_loss_comparison/v1/loss_predictions.csv"
XGBOOST_ARCHIVE = (
    PROJECT / "results/week8/adaptive_nested_cv/4d7475bdec3d/original_search_replay/outer_predictions.csv"
)
EVALUATION = PROJECT / "results/week9/weighted_evaluation/v1/weighted_evaluation.csv"
STATES = dict(enumerate((
    "Johor", "Kedah", "Kelantan", "Melaka", "Negeri Sembilan", "Pahang", "Pulau Pinang",
    "Perak", "Perlis", "Selangor", "Terengganu", "Sabah", "Sarawak", "Kuala Lumpur",
    "Labuan", "Putrajaya",
), start=1))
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
METRICS = ("mae_rm", "rmse_rm", "mean_error_rm")


def load_evaluation_rows():
    archive, source, protocol, _, features, wages, splits, deciles, setup_hash, data_hash = week8.setup()
    frame = pd.DataFrame({"actual_rm": wages, "decile": deciles.astype(int)})
    for fold, (_, validation) in enumerate(splits, 1):
        frame.loc[features.index[validation], "fold"] = fold
    frame["fold"] = frame["fold"].astype(int)
    frame = frame.sort_index()
    ids = set(frame.index)
    weights = pd.read_csv(
        source, usecols=[protocol["target"], "Weight"],
        skiprows=lambda row: row > 0 and row - 1 not in ids,
        float_precision="round_trip",
    )
    weights.index = frame.index
    np.testing.assert_allclose(weights[protocol["target"]], frame["actual_rm"], rtol=0, atol=1e-9)
    frame["weight"] = weights["Weight"]
    if not np.isfinite(frame["weight"]).all() or not frame["weight"].gt(0).all():
        raise ValueError("Survey weights must be positive and finite.")

    frame["State"] = features["State"].astype(int).map(STATES)
    frame["Residence"] = features["Strata"].astype(int).map({1: "Urban", 2: "Rural"})
    frame["Sex"] = features["Sex"].astype(int).map({1: "Male", 2: "Female"})
    frame["Ethnic group"] = features["Ethnic_Group"].astype(int).map(
        {1: "Bumiputera", 2: "Chinese", 3: "Indian", 4: "Other ethnic groups"}
    )
    labels = {code: f"{code} · {name}" for code, name in MSIC.items()}
    frame["Industry"] = features["Industry_Section"].map(labels)
    frame["Occupation"] = features["Occupation_Group"]
    if frame[list(DIMENSIONS)].isna().any().any():
        raise ValueError("Development rows contain an unlabelled subgroup.")
    decile_file = archive / "development_oof_diagnostics/oof_error_by_actual_wage_decile.csv"
    decile_reference = pd.read_csv(decile_file).set_index("Actual Wage Decile")["Rows"]
    if (
        set(decile_reference.index) != set(range(1, 11))
        or frame["decile"].value_counts().to_dict() != decile_reference.to_dict()
    ):
        raise ValueError("The original actual-wage deciles did not match.")

    direct = pd.read_csv(
        archive / "development_oof_diagnostics/oof_predictions_with_deciles.csv",
        float_precision="round_trip",
    ).rename(columns={
        "Actual G8": "actual_rm", "Predicted G8": "prediction_rm",
        "Outer Fold": "fold", "Actual Wage Decile": "decile",
    })
    direct_prediction = align_prediction(direct, frame, "Week 6 direct-exp baseline")
    return frame, direct_prediction, setup_hash, data_hash


def align_prediction(block, frame, label):
    block = block.set_index("source_row_id").sort_index()
    if not block.index.equals(frame.index):
        raise ValueError(f"Source IDs differ for {label}.")
    np.testing.assert_array_equal(block["fold"], frame["fold"])
    np.testing.assert_array_equal(block["decile"], frame["decile"])
    np.testing.assert_allclose(block["actual_rm"], frame["actual_rm"], rtol=0, atol=1e-9)
    if not np.isfinite(block["prediction_rm"]).all():
        raise ValueError(f"Non-finite prediction for {label}.")
    return block["prediction_rm"]


def load_candidate_predictions(frame):
    catboost = pd.read_csv(CATBOOST_ARCHIVE, float_precision="round_trip").rename(
        columns={"wage_decile": "decile"}
    ).assign(model="CatBoost")
    replay = pd.read_csv(XGBOOST_ARCHIVE, float_precision="round_trip")
    xgboost = replay.loc[replay["model"].eq("XGBoost")].rename(columns={
        "actual_g8_rm": "actual_rm", "predicted_g8_rm": "prediction_rm",
        "outer_fold": "fold", "actual_wage_decile": "decile",
    }).assign(target="ln(G8)", loss="RMSE")
    archives = pd.concat([catboost, xgboost], ignore_index=True).groupby(
        ["model", "target", "loss"], sort=False
    )
    if set(archives.groups) != set(FITS):
        raise ValueError("Expected the five configurations from the weighted evaluation.")
    return pd.DataFrame({FITS[key]: align_prediction(rows, frame, FITS[key]) for key, rows in archives})


def restore_smearing(frame, direct, setup_hash, data_hash):
    replay = json.loads(CACHE.read_text())
    metadata = replay["inputs"]
    if (metadata["loader_setup_sha256"], metadata["development_sha256"]) != (setup_hash, data_hash):
        raise ValueError("The smearing calibration belongs to a different development split.")
    if set(replay["folds"]) != set(map(str, frame["fold"].unique())):
        raise ValueError("The smearing calibration must cover all outer folds.")
    predictions = pd.DataFrame({"Direct exp": direct}, index=frame.index)
    for fold, group in frame.groupby("fold"):
        calibration = replay["folds"][str(fold)]
        val = direct.loc[group.index]
        bins = np.searchsorted(calibration["log_cutoffs"], np.log(val), side="right")
        predictions.loc[group.index, "Global Duan"] = val * calibration["global_factor"]
        predictions.loc[group.index, "Conditional smearing"] = val * np.asarray(
            calibration["conditional_factors"]
        )[bins]
    return predictions


def error_metrics(error, weights=None):
    return {
        "mae_rm": float(np.average(np.abs(error), weights=weights)),
        "rmse_rm": float(np.sqrt(np.average(np.square(error), weights=weights))),
        "mean_error_rm": float(np.average(error, weights=weights)),
    }


def error_profile(frame, predictions, group_key):
    """Use the same residuals for equal-weight and survey-weighted scoring."""
    rows = []
    for group, records in frame.groupby(group_key, sort=True):
        weight = records["weight"].to_numpy()
        actual = records["actual_rm"].to_numpy()
        observed = {
            group_key: group, "n": len(records),
            "weight_share_pct": 100 * weight.sum() / frame["weight"].sum(),
            "actual_mean_rm": actual.mean(),
        }
        for configuration in predictions:
            error = predictions.loc[records.index, configuration].to_numpy() - actual
            equal = error_metrics(error)
            weighted = error_metrics(error, weight)
            rows.append({
                **observed, "configuration": configuration, **equal,
                **{f"weighted_{metric}": value for metric, value in weighted.items()},
            })
    return pd.DataFrame(rows)


def check_rollup(table, frame, predictions):
    for name, groups in table.groupby("configuration"):
        if groups["n"].sum() != len(frame):
            raise ValueError(f"Some rows are missing from the profile for {name}.")
        np.testing.assert_allclose(groups["weight_share_pct"].sum(), 100, rtol=0, atol=1e-10)
        error = predictions[name].to_numpy() - frame["actual_rm"].to_numpy()
        for prefix, mass, weights in (
            ("", groups["n"], None),
            ("weighted_", groups["weight_share_pct"], frame["weight"]),
        ):
            expected = error_metrics(error, weights)
            for metric, value in expected.items():
                grouped = groups[prefix + metric]
                restored = (np.sqrt(np.average(np.square(grouped), weights=mass))
                            if metric == "rmse_rm" else np.average(grouped, weights=mass))
                np.testing.assert_allclose(restored, value, rtol=0, atol=1e-8)


def check_weighted_evaluation(frame, predictions):
    reference = pd.read_csv(EVALUATION).replace({"training_loss": {"Squared": "RMSE", "Absolute": "MAE"}})
    if len(reference) != len(FITS):
        raise ValueError("The archived weighted evaluation has a different configuration count.")
    for row in reference.itertuples(index=False):
        name = FITS[row.model, row.target, row.training_loss]
        error = predictions[name].to_numpy() - frame["actual_rm"].to_numpy()
        equal, weighted = error_metrics(error), error_metrics(error, frame["weight"])
        np.testing.assert_allclose(
            [equal["mae_rm"], equal["rmse_rm"], weighted["mae_rm"], weighted["rmse_rm"]],
            [row.mae_rm, row.rmse_rm, row.weighted_mae_rm, row.weighted_rmse_rm], rtol=0, atol=1e-8,
        )


def check_week7_smearing(frame, predictions):
    original_names = dict(zip(SMEARING, ["B Direct exp", "C Duan smearing", "Conditional smearing"]))
    historical = pd.read_csv(WEEK7 / "remedy_metrics.csv").set_index(["Group", "Method"])
    groups = {
        "All": frame.index,
        "D1": frame.index[frame["decile"].eq(1)],
        "D10": frame.index[frame["decile"].eq(10)],
        "P99+": frame.index[frame["actual_rm"].ge(frame["actual_rm"].quantile(0.99))],
    }
    for group, ids in groups.items():
        for name, old_name in original_names.items():
            error = predictions.loc[ids, name] - frame.loc[ids, "actual_rm"]
            values = error_metrics(error)
            old = historical.loc[(group, old_name)]
            np.testing.assert_allclose(
                [len(ids), values["mae_rm"], values["rmse_rm"], values["mean_error_rm"],
                 100 * error.lt(0).mean()],
                old[["Rows", "MAE (RM)", "RMSE (RM)", "Mean error (RM)", "Underpredicted (%)"]].to_numpy(dtype=float),
                rtol=0, atol=1e-7,
            )


def log_loss_contrast(decile_errors):
    squared = decile_errors.loc[decile_errors["configuration"].eq(LOG_SQUARED)].set_index("decile")
    absolute = decile_errors.loc[decile_errors["configuration"].eq(LOG_ABSOLUTE)].set_index("decile")
    gap = squared["mae_rm"] - absolute["mae_rm"]
    weighted_gap = squared["weighted_mae_rm"] - absolute["weighted_mae_rm"]
    return pd.DataFrame({
        "n": squared["n"], "weight_share_pct": squared["weight_share_pct"],
        "mae_gap_rm": gap, "weighted_mae_gap_rm": weighted_gap,
        "pooled_mae_contribution_rm": gap * squared["n"] / squared["n"].sum(),
        "pooled_weighted_mae_contribution_rm": weighted_gap * squared["weight_share_pct"] / 100,
    }).reset_index()


def d10_pairs(frame, global_duan):
    block = frame.loc[frame["decile"].eq(10)].sort_index().copy()
    block["corrected_rm"] = global_duan
    block["relative_error"] = block["corrected_rm"] / block["actual_rm"] - 1
    severe_label = "At least 30% underpredicted"
    accurate_label = "Within 10% of actual"
    block["error_group"] = np.select(
        [block["relative_error"].le(-0.30), block["relative_error"].abs().le(0.10)],
        [severe_label, accurate_label], default="Other",
    )
    observed = block.groupby("error_group").agg(
        Records=("actual_rm", "size"),
        Mean_actual=("actual_rm", "mean"),
        Mean_corrected_prediction=("corrected_rm", "mean"),
    ).sort_index()
    earlier = pd.read_csv(WEEK7 / "d10_error_groups.csv").set_index("Error group").sort_index()
    np.testing.assert_array_equal(observed.index, earlier.index)
    np.testing.assert_allclose(observed, earlier, rtol=0, atol=1e-7)

    matches = []
    for fold, rows in block.groupby("fold"):
        severe = rows.loc[rows["error_group"].eq(severe_label)]
        accurate = rows.loc[rows["error_group"].eq(accurate_label)]
        gap = np.abs(np.log(severe["actual_rm"].to_numpy())[:, None] - np.log(accurate["actual_rm"].to_numpy()))
        eligible = gap <= np.log(1.05)
        case_pos, control_pos = linear_sum_assignment(np.where(eligible, gap, len(rows) + 1.0))
        valid = eligible[case_pos, control_pos]
        s = severe.iloc[case_pos[valid]]
        a = accurate.iloc[control_pos[valid]]
        matches.append(pd.DataFrame({
            "fold": fold,
            "severe_row_id": s.index.to_numpy(), "accurate_row_id": a.index.to_numpy(),
            "severe_industry": s["Industry"].to_numpy(), "accurate_industry": a["Industry"].to_numpy(),
            "severe_occupation": s["Occupation"].to_numpy(), "accurate_occupation": a["Occupation"].to_numpy(),
            "severe_actual_rm": s["actual_rm"].to_numpy(), "accurate_actual_rm": a["actual_rm"].to_numpy(),
            "severe_predicted_rm": s["corrected_rm"].to_numpy(), "accurate_predicted_rm": a["corrected_rm"].to_numpy(),
            "actual_wage_gap_pct": 100 * np.expm1(gap[case_pos[valid], control_pos[valid]]),
            "prediction_log_gap": np.log(s["corrected_rm"].to_numpy() / a["corrected_rm"].to_numpy()),
        }))
    pairs = pd.concat(matches, ignore_index=True)
    used = pd.concat([pairs["severe_row_id"], pairs["accurate_row_id"]], ignore_index=True)
    if not used.is_unique or not pairs["actual_wage_gap_pct"].le(5 + 1e-8).all():
        raise ValueError("The matches must be unique and within the original wage caliper.")
    by_fold = pairs.groupby("fold").agg(
        Pairs=("actual_wage_gap_pct", "size"),
        Median_wage_gap_pct=("actual_wage_gap_pct", "median"),
        Mean_prediction_log_gap=("prediction_log_gap", "mean"),
    )
    prior = pd.read_csv(WEEK7 / "d10_shap_pairs_by_fold.csv").set_index("Fold")
    manifest = json.loads((WEEK7 / "completed.json").read_text())
    np.testing.assert_array_equal(by_fold.index, prior.index)
    np.testing.assert_allclose(by_fold, prior, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        [len(pairs), pairs["actual_wage_gap_pct"].median()],
        [manifest["matched_shap_pairs"], manifest["median_actual_wage_gap_pct"]], rtol=0, atol=1e-8,
    )
    return block, pairs, by_fold


def d10_industry_occupation(d10, pairs):
    block = d10.rename(columns={"Industry": "industry", "Occupation": "occupation"})
    block["severe"] = block["error_group"].eq("At least 30% underpredicted")
    block["severe_weight"] = block["weight"] * block["severe"]
    keys = ["industry", "occupation"]
    counts = block.groupby(keys).agg(
        d10_records=("severe", "size"), severe_records=("severe", "sum"),
        d10_weight=("weight", "sum"), severe_weight=("severe_weight", "sum"),
    )
    counts["severe_rate_pct"] = (100 * counts["severe_records"] / counts["d10_records"])
    counts["weighted_severe_rate_pct"] = (100 * counts["severe_weight"] / counts["d10_weight"])
    counts["share_of_severe_pct"] = (100 * counts["severe_records"] / counts["severe_records"].sum())
    for side in ("severe", "accurate"):
        member_counts = pairs[[f"{side}_industry", f"{side}_occupation"]].set_axis(keys, axis=1).value_counts()
        counts[f"matched_{side}_records"] = member_counts.reindex(counts.index, fill_value=0)
    counts["matched_count_difference"] = counts["matched_severe_records"] - counts["matched_accurate_records"]
    np.testing.assert_array_equal(
        counts[["d10_records", "severe_records", "matched_severe_records", "matched_accurate_records"]].sum(),
        [len(d10), block["severe"].sum(), len(pairs), len(pairs)],
    )
    order = ["d10_records", "severe_records", "severe_rate_pct", "weighted_severe_rate_pct",
             "share_of_severe_pct", "matched_severe_records", "matched_accurate_records", "matched_count_difference"]
    return counts[order].reset_index().sort_values(
        ["severe_records", "d10_records", "industry", "occupation"], ascending=[False, False, True, True]
    ).reset_index(drop=True)

