"""Verify or assemble a public, aggregate-only record of a finished development run."""

import argparse
import json
from importlib.metadata import version

from week10_methods.data import ROOT, check, sha

from .protocol import HERE, OUT, save_json

TABLES = """candidates splits linear_inner inner_curves best_inner joint_selection budget_path round_boundary
outer_scores rule_scores fold_scores paired_by_fold round_check_oof weight_training grouped_sensitivity
decile_errors predicted_decile_errors subgroups_n20 survey_decomposition high_wage industry_occupation_n20
pair_counts shap_reconstruction shap_blocks shap_interactions shap_pairs""".split()
PLOTS = ["outer_comparison", "selection_curve", "wage_errors", "group_shap"]
REPORTS = ["protocol", "selection_lock", "development_model", "shap_protocol", "verification"]
SOURCES = """__init__ protocol engine search controls select models evaluate sensitivity diagnostics
explain verify checks figures release run""".split()


def paths():
    sources = (
        [HERE / (s + ".py") for s in SOURCES]
        + [HERE.parent / "week10_features.json"]
        + [
            HERE.parent / "week10_methods" / s
            for s in ["__init__.py", "archive.json", "data.py", "linear.py", "duplicates.py"]
        ]
    )
    sources += [ROOT / "requirements-week10-selection.txt"]
    aggregate = (
        [OUT / (s + ".csv") for s in TABLES]
        + [OUT / (s + ".png") for s in PLOTS]
        + [OUT / (s + ".json") for s in REPORTS]
    )
    return sources + aggregate


def manifest():
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in paths()}


def seal():
    for stem in TABLES:
        header = (OUT / (stem + ".csv")).read_text().splitlines()[0]
        check(
            not any(
                x in header
                for x in [
                    "source_row_id",
                    "case_pos",
                    "control_pos",
                    "actual_rm,",
                    "prediction_rm,",
                ]
            ),
            "Unexpected record field",
        )
    document = dict(
        aggregate_files=len(TABLES) + len(PLOTS) + len(REPORTS),
        holdout_evaluated=False,
        notes="Published paths contain code, rules, aggregate figures and statistics. No model, record-level output or microdata.",
        versions={
            s: version(s) for s in ["joblib", "threadpoolctl", "matplotlib", "nbclient", "nbformat"]
        },
        files=manifest(),
    )
    save_json(OUT / "release.json", document)
    review()


def review():
    m = json.loads((OUT / "release.json").read_text())
    check(m["files"] == manifest(), "A file in the release changed")
    print("Verified", len(m["files"]), "source and summary files.")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seal", action="store_true")
    if a.parse_args().seal:
        seal()
    else:
        review()
