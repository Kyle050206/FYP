"""Fast smoke tests for the implementation, with artificial outcomes. No experiment files."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from .explain import BLOCK_ID, MASKS, PAIRS, SWITCH, K, coalitions, explain_values
from .models import fit_boost, persist
from .protocol import BOOST, FAMILIES, PLAN, N, samples
from .select import rank


def run():
    rng = np.random.default_rng(31)
    x = pd.DataFrame({col: rng.integers(1, 5, size=500) for col in PLAN["inputs"]})
    x["Age"] += 25
    x["Highest_Certificate_Obtained"] = np.where(
        x["Educational_Attainment"] == 1, "9", rng.integers(1, 9, 500).astype(str)
    )
    d = SimpleNamespace(x=x, y=rng.lognormal(7.5, 0.5, size=500), weight=rng.uniform(0.2, 2, 500))
    tr, va = np.arange(400), np.arange(400, 500)
    assert len(set(BLOCK_ID)) == 9
    np.testing.assert_array_equal(SWITCH[:, 6], SWITCH[:, -1])
    bits = (MASKS[:, None] >> np.arange(K)) & 1
    y = 2 + bits[:, 0] + bits[:, 1] * bits[:, 2] * 12
    phi, z = explain_values(y[None, :])
    np.testing.assert_allclose(phi[0], [1, 6, 6, 0, 0, 0, 0, 0, 0], atol=1e-8)
    np.testing.assert_allclose(z[0, PAIRS.index((1, 2))], 12)
    for f in FAMILIES:
        assert len(set(map(str, samples(f)))) == N
    t = pd.DataFrame(
        [
            [0, "A", 2, 100, 100.0],
            [0, "A", 1, 200, 100.0],
            [0, "A", 1, 100, 100.0],
            [0, "B", 1, 100, 100.0],
        ],
        columns=["scope", "arm", "candidate", "rounds", "mean_mae_rm"],
    )
    best = rank(t, ["B", "A"])
    assert (
        best.arm.tolist() == ["B", "A"]
        and best.iloc[-1].candidate == 1
        and best.iloc[-1].rounds == 100
    )
    with TemporaryDirectory() as td, patch("week10_selection.models.GRID", [100, 200]):
        for arm in BOOST:
            family = arm.split("_")[0]
            cfg = samples(family)[0].copy()
            if family == "CatBoost":
                cfg["depth"] = 4
            m = fit_boost(d, tr, va, arm, cfg, 100, weighted=arm.endswith("L1"))
            path = Path(td) / "model.joblib"
            persist(m, path, x.iloc[va])
            a = joblib.load(path)
            obs = a.predict(x.iloc[va[:2]])
            v = coalitions(a, d, va[:2], tr[:4])["RM"]
            np.testing.assert_allclose(v[:, -1], obs, rtol=1e-6, atol=1e-5)
            np.testing.assert_allclose(
                v[:, 0], a.predict(x.iloc[tr[:4]]).mean(), rtol=1e-6, atol=1e-5
            )
            explain_values(v)
            try:
                a.predict(x.iloc[va].assign(Weight=2))
            except ValueError:
                pass
            else:
                raise AssertionError("Unexpected input was accepted")
            print("Passed", arm)
    print("Tie, representation, prediction, group and additive checks completed.")


if __name__ == "__main__":
    run()
