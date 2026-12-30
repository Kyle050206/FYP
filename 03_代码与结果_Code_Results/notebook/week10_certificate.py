"""Week 10. Check the certificate field and compare education inputs on development rows only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

import week8_catboost_loss_experiment as history

RULES = Path(__file__).with_name("week10_features.json")
PLAN = history.read_json(RULES)
BASE = history.PROJECT / "results/final_model_selection/v1"
OUT = history.PROJECT / "results/week10/education/v1"
CERT, EDU = "Highest_Certificate_Obtained", "Educational_Attainment"
ARMS = ("F0", "F1-add", "F1-replace")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def development():
    """Reuse only the development loader and static type casts. It checks Week 6 row hashes."""
    _, path, protocol, setup, x, y, splits, deciles, layout_hash, data_hash = history.setup()
    old = history.read_json(BASE / "selection_protocol.json")
    require(old["setup_sha256"] == layout_hash and old["development_sha256"] == data_hash,
            "Input data or mapping changed since Week 9.")
    require(len(x) == 21940 and len(splits) == 5 and x.index.is_unique, "Unexpected development set.")
    require(PLAN["inputs"] == list(x.columns) + [CERT] and PLAN["target"] == protocol["target"],
            "Unexpected feature list or target.")
    require(PLAN["categorical"] == old["categorical_features"] + [CERT], "Check categorical features.")
    require(PLAN["primary"] == "F1-add", "Unexpected primary feature set.")
    ids = set(x.index)
    extra = pd.read_csv(path, usecols=[CERT, EDU, PLAN["target"], "Weight"],
                        skiprows=lambda i: i > 0 and i - 1 not in ids,
                        dtype={CERT: "string"}, keep_default_na=False)
    extra.index = pd.Index(sorted(ids), name=x.index.name)
    extra = extra.loc[x.index]
    np.testing.assert_allclose(extra[PLAN["target"]], y, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(extra[EDU], x[EDU].astype(int))
    cert = extra[CERT].str.strip()
    codes = set(PLAN["certificate_codes"])
    require(cert.str.fullmatch(r"0?[1-9]").all(), "Blank or unknown certificate code.")
    cert = cert.str.lstrip("0").astype(str)
    require(set(cert) == codes, "Unexpected certificate code coverage.")
    require((cert.eq("9") == extra[EDU].eq(1)).all(), "Check the no-formal-education category.")
    require((extra.Weight > 0).all() and np.isfinite(extra.Weight).all(), "Invalid survey weights.")
    frame = setup["prepare_catboost_frame"](x)
    frame[CERT] = cert
    count_table = pd.crosstab(cert, extra[EDU]).reindex(sorted(codes), fill_value=0)
    count_table.columns = ["no_formal", "primary", "secondary", "tertiary"]
    count_table["rows"] = count_table.sum(axis=1)
    count_table.insert(0, "label", count_table.index.map(PLAN["certificate_codes"]))
    coverage = []
    for fold, (train, valid) in enumerate(splits, 1):
        inner = KFold(3, shuffle=True, random_state=protocol["inner_seed"])
        subsets = [("outer", train, valid)] + [(f"inner_{j}", train[a], train[b])
                                              for j, (a, b) in enumerate(inner.split(train), 1)]
        for stage, a, b in subsets:
            train_counts, valid_counts = cert.iloc[a].value_counts(), cert.iloc[b].value_counts()
            require(not (set(valid_counts.index) - set(train_counts.index)), "Unseen certificate category.")
            for c in sorted(codes):
                coverage.append([fold, stage, c, train_counts.get(c, 0), valid_counts.get(c, 0)])
    coverage = pd.DataFrame(coverage, columns=["fold", "split", "code", "train", "validation"])
    return frame, y, deciles, extra.Weight, splits, count_table.reset_index(), coverage


def archived_control(frame, y, deciles, weight, splits):
    def subset(name):
        table = pd.read_csv(BASE / name, float_precision="round_trip")
        return table.loc[table.target.eq("ln(G8)") & table.loss.eq("MAE")]
    ref = subset("outer_predictions.csv").set_index("source_row_id", verify_integrity=True)
    require(set(ref.index) == set(y.index), "Archived rows changed.")
    ref = ref.loc[frame.index]
    np.testing.assert_allclose(ref.actual_rm, y, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ref.weight, weight, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(deciles, ref.wage_decile)
    settings = subset("fold_settings.csv").set_index("fold", verify_integrity=True)
    require(set(settings.index) == set(range(1,6)), "Missing fold settings.")
    for fold, (_, valid) in enumerate(splits, 1):
        require(ref.fold.iloc[valid].eq(fold).all(), "Fold mismatch.")
    return ref, settings.settings.to_dict()


def inputs(frame):
    """Return the original, main and replacement predictor matrices in fixed column order."""
    base = [name for name in PLAN["inputs"] if name != CERT]
    return {"F0": frame[base], "F1-add": frame[PLAN["inputs"]],
            "F1-replace": frame[[CERT if col == EDU else col for col in base]]}


def compare(workers=2):
    frame, y, deciles, weight, splits, counts, coverage = development()
    ref, settings = archived_control(frame, y, deciles, weight, splits)
    old = history.read_json(BASE / "selection_protocol.json")
    require(version("catboost") == old["catboost_version"], "Use the archived CatBoost version.")
    predictions = ref[["fold"]].copy()
    for arm in ARMS:
        predictions[arm] = np.nan
    mats = inputs(frame)
    jobs = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fold, (tr, va) in enumerate(splits, 1):
            for arm, mat in mats.items():
                cats = [c for c in PLAN["categorical"] if c in mat]
                future = pool.submit(history.fit_predict, mat.iloc[tr], mat.iloc[va],
                                     y.iloc[tr].to_numpy(), cats, old["fit_seed"],
                                     "ln(G8)", "MAE", settings[fold])
                jobs[future] = (arm, fold, va)
        for future in as_completed(jobs):
            arm, fold, va = jobs[future]
            result = future.result()
            if arm == "F0":
                np.testing.assert_allclose(result, ref.prediction_rm.iloc[va], atol=1e-7, rtol=0)
            predictions.loc[y.index[va], arm] = result
            print(f"{arm}  fold {fold} complete", flush=True)
    require(np.isfinite(predictions).all().all() and (predictions > 0).all().all(), "Invalid prediction.")
    OUT.mkdir(parents=True, exist_ok=True)
    history.save_csv(counts, OUT / "certificate_by_education.csv")
    history.save_csv(coverage, OUT / "certificate_coverage.csv")
    history.save_csv(predictions.sort_index().reset_index(), OUT / "oof_predictions.csv")
    manifest = dict(plan=PLAN, rows=len(y), fits=15, fit_seed=old["fit_seed"],
                    fold_settings={str(f): json.loads(s) for f, s in settings.items()},
                    inputs_by_arm={arm:list(m.columns) for arm,m in mats.items()},
                    max_abs_f0_replay_error_rm=float((predictions.F0-ref.prediction_rm).abs().max()),
                    versions={pkg:version(pkg) for pkg in ("catboost","numpy","pandas","scikit-learn")},
                    hashes={p.name:history.digest(p) for p in [
                        Path(__file__), RULES, Path(history.__file__), BASE / "fold_settings.csv",
                        BASE / "outer_predictions.csv", OUT / "oof_predictions.csv"]},
                    development_sha256=old["development_sha256"],
                    certificate_sha256=hashlib.sha256(frame[CERT].to_csv().encode()).hexdigest())
    history.save_json(manifest, OUT / "manifest.json")
    return predictions


if __name__ == "__main__":
    compare()

