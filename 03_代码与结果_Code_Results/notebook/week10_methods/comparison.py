"""Compare the same log absolute loss for the additive linear model and CatBoost."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import CERT, PLAN, PRIVATE, ROOT, RULE, check, load, save, scores, sha, split
from .duplicates import cat_predict
from .linear import LADLOG, design, median_regression


def reference(data, workers=2, refit=False):
    # On the original project use the verified prediction table. A standalone checkout can refit.
    original = ROOT / "results/week10/education/v1"
    path = original / "oof_predictions.csv"
    if path.is_file() and not refit:
        doc = json.loads((original / "manifest.json").read_text())
        check(sha(path.read_bytes()) == doc["hashes"][path.name], "Prior predictions changed")
        check(
            doc["fold_settings"] == {k: v["week9_log_absolute"] for k, v in RULE["folds"].items()},
            "Certificate check used different settings",
        )
        check(doc["plan"] == PLAN, "Feature plans differ")
        ref = (
            pd.read_csv(path, float_precision="round_trip")
            .set_index("source_row_id")
            .loc[data.x.index]
        )
        np.testing.assert_array_equal(ref.fold, data.fold)
        return ref[["F0", "F1-add"]]
    cols = {"F0": data.x.drop(columns=CERT), "F1-add": data.x}
    out = pd.DataFrame(index=data.x.index, columns=list(cols), dtype=float)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(
                cat_predict, x, data.y, tr, va, RULE["folds"][str(k)]["week9_log_absolute"]
            ): (key, va)
            for key, x in cols.items()
            for k, tr, va in split(data.fold)
        }
        for job in as_completed(jobs):
            key, va = jobs[job]
            out.loc[out.index[va], key] = job.result()
    return out


def run(workers=2, refit=False):
    d = load()
    tree = reference(d, workers, refit)
    previous = pd.read_csv(PRIVATE / "linear_oof_original.csv", float_precision="round_trip")
    original = previous.set_index("source_row_id").loc[d.x.index]
    np.testing.assert_array_equal(original.fold, d.fold)
    lin = pd.DataFrame({"F0": np.nan, "F1-add": original[LADLOG].values}, index=d.x.index)
    with threadpool_limits(limits=1):
        for k, tr, va in split(d.fold):
            A, B, terms, _ = design(d.x.iloc[tr], d.x.iloc[va])
            keep = [i for i, name in enumerate(terms) if not name.startswith(CERT + "_")]
            beta, _gap = median_regression(A[:, keep], np.log(d.y[tr]))
            lin.loc[lin.index[va], "F0"] = np.exp(B[:, keep] @ beta)
            check(lin.loc[lin.index[va], "F0"].median() > 100, "Verify RM back-transformation")
    by_band = []
    for band in range(1, 11):
        pos = d.decile == band
        linear_error = lin["F1-add"].to_numpy()[pos] - d.y[pos]
        tree_error = tree["F1-add"].to_numpy()[pos] - d.y[pos]
        by_band.append(
            {
                "actual_wage_decile": band,
                "rows": int(pos.sum()),
                "linear_mae_rm": abs(linear_error).mean(),
                "tree_mae_rm": abs(tree_error).mean(),
                "saving_rm": abs(linear_error).mean() - abs(tree_error).mean(),
                "contribution_to_overall_rm": (abs(linear_error) - abs(tree_error)).sum()
                / len(d.y),
                "linear_bias_rm": linear_error.mean(),
                "tree_bias_rm": tree_error.mean(),
            }
        )
    save(pd.DataFrame(by_band), "matched_by_decile.csv")
    records = []
    for name, frame in [("Linear", lin), ("CatBoost", tree)]:
        for arm in frame:
            pred = frame[arm].to_numpy()
            for f, idx in [(0, None)] + [(k, va) for k, tr, va in split(d.fold)]:
                records.append(dict(model=name, inputs=arm, fold=f, **scores(d, pred, idx)))
    output = pd.DataFrame(records)
    pooled = output.loc[output.fold == 0].set_index(["model", "inputs"])
    np.testing.assert_allclose(
        [pooled.loc[("CatBoost", i), "mae_rm"] for i in ("F0", "F1-add")],
        [743.2202001436474, 718.8670876864198],
        atol=1e-5,
        rtol=0,
    )
    save(output, "matched_log_absolute.csv")
    save(
        pd.concat([tree.add_prefix("tree_"), lin.add_prefix("linear_")], axis=1).reset_index(),
        "matched_log_absolute_oof.csv",
        private=True,
    )
    print(pooled[["mae_rm", "rmse_rm", "r2", "d10_mae_rm"]].round(3))


if __name__ == "__main__":
    run()
