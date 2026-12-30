"""How the new settings in settings.json were drawn. Kept for the record."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc

SPACE = {
    "XGBoost": dict(seed=243, n=24, space=dict(
        learning_rate=("log", 0.005, 0.03), max_depth=[7, 9, 11, 13], min_child_weight=[1, 3, 10, 30],
        subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.5, 0.6, 0.7, 0.85])),
    "LightGBM": dict(seed=244, n=24, space=dict(
        learning_rate=("log", 0.005, 0.05), num_leaves=[63, 127, 255], min_child_samples=[10, 30, 60, 120],
        max_depth=[-1])),
    "CatBoost": dict(seed=242, n=7, space=dict(
        learning_rate=("log", 0.01, 0.03), l2_leaf_reg=("log", 1.0, 30.0), depth=[8])),
}

def draw(spec):
    u = qmc.LatinHypercube(len(spec["space"]), seed=spec["seed"]).random(spec["n"])
    rows = []
    for r in u:
        row = {}
        for v, (name, s) in zip(r, spec["space"].items()):
            row[name] = float(np.exp(np.log(s[1]) + v*np.log(s[2]/s[1]))) if s[0] == "log" else s[int(v*len(s))]
        rows.append(row)
    return rows

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    old = json.loads((here.parent/"week10_f0/protocol_config.json").read_text())["candidates"]["CatBoost"]
    out = {f: [dict(draw=101+i, params=p) for i, p in enumerate(draw(s))] for f, s in SPACE.items()}
    # Week 10 draw 9 won every CatBoost log L1 search near the 4,800 limit. It is repeated with more rounds.
    out["CatBoost"].append(dict(draw=109, params=next(c["params"] for c in old if c["draw"] == 9)))
    # Added on 29 December while experiment 1a was running and before any of its results were read.
    # At 4,800 rounds the depth 6 settings were still improving, so the two best of them get more rounds too.
    for new, original in ((110, 24), (111, 6)):
        out["CatBoost"].append(dict(draw=new, params=next(c["params"] for c in old if c["draw"] == original)))
    # Added on 30 December. On all development records LightGBM raw L1 chose the most leaves (255) and the smallest
    # leaf (10), and was RM 2.96 better there than inside the range, above the RM 1 line fixed beforehand.
    # These settings continue outwards and are given to all four LightGBM specifications.
    more = dict(seed=245, n=6, space=dict(learning_rate=("log", 0.003, 0.012), num_leaves=[255, 511],
                min_child_samples=[3, 5, 10], max_depth=[-1]))
    out["LightGBM"] += [dict(draw=125+i, params=p) for i, p in enumerate(draw(more))]
    (here/"settings.json").write_text(json.dumps(out, indent=1)+"\n")
    print({f: len(v) for f, v in out.items()})
