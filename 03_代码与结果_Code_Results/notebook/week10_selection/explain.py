"""Exact group Shapley values for a finite training reference, on held-out predictions.

The per-fold sampling, number of reference rows and matching rule follow Week 9.
Education and certificate travel together. The other blocks may still form rare hybrids.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import comb
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from week10_methods.data import CERT, EDU, PLAN, check, sha
from week10_methods.duplicates import cat_frame

from .controls import read, save
from .evaluate import aligned, evaluated, local, modelpath
from .protocol import OUT, PRIVATE, partition, save_json

SEED = 90831
BLOCKS = ["Education + certificate" if col == EDU else col for col in PLAN["inputs"] if col != CERT]
BLOCK_ID = [
    BLOCKS.index("Education + certificate" if col in (EDU, CERT) else col) for col in PLAN["inputs"]
]
K = len(BLOCKS)
PAIRS = list(combinations(range(K), 2))
MASKS = np.arange(1 << K)
SWITCH = ((MASKS[:, None] >> np.array(BLOCK_ID)) & 1).astype(bool)


def explain_values(v):
    """Assign group contributions. Pair effects use the full Shapley interaction index."""
    check(v.shape[1] == (1 << K), "Missing subsets")
    card = np.array([int(i).bit_count() for i in MASKS])
    f = []
    for i in range(K):
        a = 1 << i
        s = MASKS[(MASKS & a) == 0]
        weights = np.array([1 / (K * comb(K - 1, k)) for k in card[s]])
        f.append((v[:, s | a] - v[:, s]) @ weights)
    phi = np.column_stack(f)
    np.testing.assert_allclose(v[:, 0] + phi.sum(axis=1), v[:, -1], rtol=1e-10, atol=1e-8)
    interactions = []
    for i, j in PAIRS:
        a, b = 1 << i, 1 << j
        s = MASKS[(MASKS & (a | b)) == 0]
        weights = np.array([1 / ((K - 1) * comb(K - 2, k)) for k in card[s]])
        interactions.append((v[:, s | a | b] - v[:, s | a] - v[:, s | b] + v[:, s]) @ weights)
    return phi, np.column_stack(interactions)


def panel(d, k, pairs):
    tr, va = partition(d, k)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k, 0]))
    sample = np.sort(
        np.concatenate([rng.choice(va[d.decile[va] == j], 12, replace=False) for j in range(1, 11)])
    )
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k, 1]))
    refs = np.concatenate(
        [
            rng.choice(t, 2, replace=False)
            for t in np.array_split(tr[np.argsort(d.y[tr], kind="stable")], 10)
        ]
    )
    matched = pairs.loc[pairs.fold.eq(k), ["case_pos", "control_pos"]].to_numpy().ravel()
    q = np.union1d(sample, matched)
    check(
        np.isin(q, va).all() and np.isin(refs, tr).all() and len(np.unique(refs)) == 20,
        "Panel leak",
    )
    check(len(sample) == 120 and len(q) == len(np.unique(q)), "Panel coverage")
    return q, refs, np.isin(q, sample)


def hybrid_predictor(fitted, x):
    family = fitted.arm.split("_")[0]
    if family == "CatBoost":
        from catboost import Pool

        frame = cat_frame(x)[0]
        cats = [list(x).index(c) for c in PLAN["categorical"]]
        raw = frame.to_numpy(dtype=object)

        def predict(rows):
            data = raw[rows, np.arange(raw.shape[1])]
            pool = Pool(data, cat_features=cats, feature_names=list(x), thread_count=1)
            return fitted.model.predict(pool, thread_count=1)
    else:
        from .engine import raw_predict

        arrays = {c: x[c].to_numpy() for c in x}

        def predict(rows):
            frame = pd.DataFrame({c: arrays[c][rows[:, j]] for j, c in enumerate(x)})
            return raw_predict(fitted.model, fitted.preprocessing.transform(frame), family)

    return predict


def coalitions(fitted, d, idx, refs):
    predict = hybrid_predictor(fitted, d.x)
    # Each masked prediction uses all unobserved fields from one real training row.
    units = ["RM", "log points"] if "_log_" in fitted.arm else ["RM"]
    result = {u: np.empty((len(idx), len(MASKS))) for u in units}
    for start in range(0, len(idx), 6):
        stop = min(start + 6, len(idx))
        rows = np.where(
            SWITCH[None, :, None, :], idx[start:stop, None, None, None], refs[None, None, :, None]
        )
        raw = (
            predict(rows.reshape(-1, len(PLAN["inputs"])))
            .reshape(stop - start, len(MASKS), len(refs))
            .astype(float)
        )
        if "log points" in units:
            result["log points"][start:stop] = raw.mean(axis=2)
            raw = np.exp(raw)
        result["RM"][start:stop] = raw.mean(axis=2)
    for v in result.values():
        np.testing.assert_allclose(v[:, 0], v[0, 0], rtol=1e-7, atol=1e-7)
        check(np.isfinite(v).all(), "Invalid subset prediction")
    return result


def one_fold(k):
    with threadpool_limits(limits=1):
        d = local()
        arm = evaluated()["arm"]
        pairs = read("matched_pairs", True)
        idx, refs, sampled = panel(d, k, pairs)
        path = modelpath(k, arm)
        sha_model = sha(path.read_bytes())
        info = read("model_registry", True)
        check(
            sha_model
            == info.loc[info.scope.eq(k) & info.arm.eq(arm) & info.cap.eq(2400), "sha256"].item(),
            "Wrong fold model",
        )
        cache = PRIVATE / f"shap_fold_{k}.npz"
        key = sha(Path(__file__).read_bytes() + sha_model.encode() + idx.tobytes() + refs.tobytes())
        units = ["RM", "log points"] if "_log_" in arm else ["RM"]
        if cache.exists():
            with np.load(cache) as z:
                check(z["digest"].item() == key, "Stale Shapley values")
                values = {u: z[u] for u in units}
        else:
            fitted = joblib.load(path)
            values = coalitions(fitted, d, idx, refs)
            tmp = cache.with_suffix(".temp.npz")
            np.savez_compressed(tmp, idx=idx, refs=refs, sampled=sampled, digest=key, **values)
            tmp.replace(cache)
        p = aligned(d, "outer_predictions")[arm].to_numpy()[idx]
        output = []
        for unit, v in values.items():
            expected = np.log(p) if unit == "log points" else p
            np.testing.assert_allclose(v[:, -1], expected, rtol=1e-6, atol=1e-6)
            phi, pair = explain_values(v)
            add = v[:, 0] + phi.sum(axis=1)
            gap = float(np.max(abs(add - expected)))
            a = pd.DataFrame(phi, columns=BLOCKS)
            a["pos"] = idx
            a["sample"] = sampled
            a["fold"] = k
            a["unit"] = unit
            a["baseline"] = v[:, 0]
            a["value"] = v[:, -1]
            a["d10"] = d.decile[idx] == 10
            output.append(
                (
                    a,
                    pair,
                    dict(
                        fold=k,
                        unit=unit,
                        panel=int(sampled.sum()),
                        explained=len(idx),
                        reference=len(refs),
                        subsets=len(MASKS),
                        max_reconstruction_error=gap,
                    ),
                )
            )
        print("Verified fold", k, arm, "panel and matches", len(idx), flush=True)
        return output


def run(workers):
    name = evaluated()["arm"]
    pairs = read("matched_pairs", True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = [item for result in pool.map(one_fold, range(1, 6)) for item in result]
    data = pd.concat([a for a, _, _ in runs], ignore_index=True)
    interactions = np.vstack([p for _, p, _ in runs])
    save(data, "shap_records", True)
    save(pd.DataFrame([s for _, _, s in runs]), "shap_reconstruction")
    summary = []
    cross = []
    pair_summary = []
    for unit, side in data.groupby("unit"):
        for cohort, sub in [
            ("All", side[side["sample"]]),
            ("D10", side[side["sample"] & side.d10]),
        ]:
            check(len(sub) == (600 if cohort == "All" else 60), "Incorrect panel size")
            z = sub[BLOCKS]
            importance = z.abs().mean()
            for block, m in importance.sort_values(ascending=False).items():
                summary.append(
                    dict(
                        cohort=cohort,
                        unit=unit,
                        block=block,
                        n=len(z),
                        mean_absolute=m,
                        mean_signed=z[block].mean(),
                        share_pct=100 * m / importance.sum(),
                    )
                )
            for j, (a, b) in enumerate(PAIRS):
                v = interactions[sub.index, j]
                cross.append(
                    dict(
                        cohort=cohort,
                        unit=unit,
                        first=BLOCKS[a],
                        second=BLOCKS[b],
                        n=len(v),
                        mean_absolute=abs(v).mean(),
                        mean_signed=v.mean(),
                    )
                )
        by_pos = side.set_index("pos", verify_integrity=True)
        s = by_pos.loc[pairs.case_pos].reset_index()
        c = by_pos.loc[pairs.control_pos].reset_index()
        np.testing.assert_array_equal(s.fold, c.fold)
        delta = s[BLOCKS] - c[BLOCKS]
        np.testing.assert_allclose(delta.sum(axis=1), s.value - c.value, rtol=1e-6, atol=1e-6)
        for b in BLOCKS:
            pair_summary.append(
                dict(
                    unit=unit,
                    block=b,
                    pairs=len(s),
                    severe_mean=s[b].mean(),
                    close_mean=c[b].mean(),
                    mean_gap=delta[b].mean(),
                    median_gap=delta[b].median(),
                    share_below_zero_pct=100 * (delta[b] < 0).mean(),
                )
            )
    save(pd.DataFrame(summary), "shap_blocks")
    save(
        pd.DataFrame(cross).sort_values(
            ["unit", "cohort", "mean_absolute"], ascending=[True, True, False]
        ),
        "shap_interactions",
    )
    save(pd.DataFrame(pair_summary).sort_values(["unit", "mean_gap"]), "shap_pairs")
    save_json(
        OUT / "shap_protocol.json",
        dict(
            arm=name,
            model_source="Corresponding outer fold, with fold-specific inner choices",
            seed=SEED,
            panel=600,
            per_fold_per_actual_decile=12,
            reference_per_training_rank_decile=2,
            matched_high_income_pairs=len(pairs),
            distinct_explained=int(data.pos.nunique()),
            blocks=BLOCKS,
            subsets=1 << K,
            unit=list(data.unit.unique()),
            education_block=[EDU, CERT],
            interpretation="Exact for a finite, interventional game. Other cross-block dependence can be broken. No causal interpretation.",
            contrasts="Severe minus accurate, same fold and actual D10, pay ratio at most 1.05.",
            interactions="Full Shapley interaction index from second differences. Not halved off-diagonal values.",
        ),
    )
    print(
        pd.DataFrame(summary).query("cohort=='All' and unit=='RM'").round(3).to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
