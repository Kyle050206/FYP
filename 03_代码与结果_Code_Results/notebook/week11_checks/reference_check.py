"""Experiment 4. Do the SHAP conclusions depend on which twenty employees serve as the reference?

Week 10 measured every contribution against 20 employees per fold, two from each tenth of training
pay. Here the same 600 employees and the same fold models are explained again with five new
reference sets, drawn by the same rule from seeds fixed here. The Week 10 set is kept as set 0.
The sampling, the exact calculation over all 512 subsets and the category labels are the Week 10
functions. The model is refitted in each outer fold with its chosen settings and checked against its saved
predictions.
"""
import json, time, os
from functools import lru_cache
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from week10_f0_pilot import core
from week10_f0_study import explain as E
from . import wider_search as W
from .base import *

SETS = (0, 1, 2, 3, 4, 5)                 # 0 = Week 10 reference employees

@lru_cache(maxsize=1)
def records():
    return W.sample()

def references(d, k, r):
    people, refs = E.panel(d, k)
    if r:
        train = parts(d, k)[0]
        rng = np.random.default_rng(np.random.SeedSequence([E.SEED, k, 100+r]))
        rank = train[np.argsort(d.y[train], kind="stable")]
        refs = np.concatenate([rng.choice(block, 2, replace=False) for block in np.array_split(rank, 10)])
        check(len(set(refs)) == 20 and not np.intersect1d(refs, people).size, "Reference overlap")
    return people, refs

def setting(name, arm, k):
    """Inner choice for this outer fold: the main experiment ("week10") or a finished wider search."""
    if name == "week10":
        old = pd.read_csv(WEEK10/"inner_choices.csv", float_precision="round_trip")
        row = old[old.plan == "primary"].set_index(["scope", "arm"]).loc[(k, arm)].copy()
        row["new_setting_wins"] = False
    else:
        row = pd.read_csv(PUBLIC/f"{name}_choices.csv", float_precision="round_trip").set_index(["scope", "arm"]).loc[(k, arm)]
    if row.new_setting_wins:
        return W.params(arm, int(row.draw)), int(row.rounds)
    family = arm.split("_")[0]
    fixed = core.get_params(arm, 1)
    for q in core.P["candidates"][family][0]["params"]:
        fixed.pop(q)
    return {**fixed, **next(c["params"] for c in core.P["candidates"][family] if c["draw"] == row.draw)}, int(row.rounds)

@lru_cache(maxsize=1)
def fold_model(name, arm, k):
    d = records()
    family = arm.split("_")[0]
    t, v = parts(d, k)
    train = d.x.iloc[t]
    every_level = train.drop_duplicates("Educational_Attainment")   # the Week 10 encoder asks for all four levels
    kw, rounds = setting(name, arm, k)
    a, b, _ = core.features(train, d.x.iloc[v], family)
    model = W.train(arm, kw, a, d.y[t], rounds)
    gap = float(np.max(abs(W.predict(model, b, arm, rounds)-saved_predictions(d, name, arm)[v])))
    check(gap < 0.01, f"第 {k} 折重训的模型和保存的预测不一致，最大差 RM {gap}")
    def forecast(x):
        rows = pd.concat([x, every_level])[list(train)].astype(train.dtypes.to_dict())
        return W.predict(model, core.features(train, rows, family)[1], arm, rounds)[:len(x)]
    return forecast, gap

def saved_predictions(d, name, arm):
    if name == "week10":
        return week10_predictions(d)[arm].to_numpy()
    frame = pd.read_csv(PRIVATE/f"{name}_predictions.csv", float_precision="round_trip").set_index("source_row_id")
    return frame.loc[d.x.index, arm].to_numpy()

def file(name, arm, k, r):
    return PRIVATE/"exp4_shap"/f"{name}_{arm}_fold{k}_set{r}.npz"

def work(task):
    name, arm, k, r = task
    start = time.time()
    with threadpool_limits(limits=1):
        d = records()
        people, refs = references(d, k, r)
        forecast, gap = fold_model(name, arm, k)
        values, _, _ = E.coalitions(d.x, people, refs, forecast)
        phi, pair = E.effects(values)
    path = file(*task)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, people=people, refs=refs, phi=phi, pair=pair, reference=values[0, 0], gap=gap)
    part.replace(path)
    return task, time.time()-start

def run(name, arm, workers):
    d = records()
    tasks = [(name, arm, k, r) for k in OUTER for r in SETS]
    todo = [t for t in tasks if not file(*t).exists()]
    print(f"主模型 {arm}（{name}）。共 {len(tasks)} 项，已完成 {len(tasks)-len(todo)} 项。", flush=True)
    W.spread(work, todo, workers, "SHAP")
    columns, main, pairs, levels = list(d.x.columns), [], [], []
    for r in SETS:
        z = []
        for k in OUTER:
            with np.load(file(name, arm, k, r)) as f:
                q = {c: f[c] for c in f.files}
            people, refs = references(d, k, r)
            check(np.array_equal(q["people"], people) and np.array_equal(q["refs"], refs), "已保存的 SHAP 和现在的抽样不一致")
            z.append(q)
        people, phi, pair = (np.concatenate([q[c] for q in z]) for c in ("people", "phi", "pair"))
        level = float(np.mean([q["reference"] for q in z]))
        x = d.x.iloc[people].reset_index(drop=True)
        rng = np.random.default_rng(1)              # how much the 600 employees themselves matter
        boot = np.array([abs(phi[q]).mean(axis=0) for q in (rng.integers(0, len(phi), len(phi)) for _ in range(2000))])
        low, high = np.percentile(boot, [2.5, 97.5], axis=0)
        place = (-boot).argsort(axis=1).argsort(axis=1)+1
        main += [dict(reference_set=r, feature=c, mean_abs_rm=float(abs(phi[:, i]).mean()), low95=float(low[i]), high95=float(high[i]),
                      best_rank95=int(np.percentile(place[:, i], 2.5)), worst_rank95=int(np.percentile(place[:, i], 97.5)),
                      reference_rm=level) for i, c in enumerate(columns)]
        pairs += [dict(reference_set=r, first=columns[i], second=columns[j], mean_abs_rm=float(abs(pair[:, h]).mean()))
                  for h, (i, j) in enumerate(E.PAIR)]
        for i, c in enumerate(columns):
            label = E.feature_label(x, c)
            for value in sorted(label.unique()):
                hit = (label == value).to_numpy()
                if hit.sum() >= 20:
                    levels.append(dict(reference_set=r, feature=c, level=value, n=int(hit.sum()), mean_rm=float(phi[hit, i].mean())))
    main, pairs = pd.DataFrame(main), pd.DataFrame(pairs)
    for t in (main, pairs):
        t["rank"] = t.groupby("reference_set").mean_abs_rm.rank(ascending=False).astype(int)
    save(main, f"exp4_{name}_contributions"); save(pairs, f"exp4_{name}_interactions"); levels = save(levels, f"exp4_{name}_levels")
    wide = levels.pivot(index=["feature", "level", "n"], columns="reference_set", values="mean_rm")
    same = (np.sign(wide).nunique(axis=1) == 1)
    signs = save(wide.assign(lowest=wide.min(axis=1), highest=wide.max(axis=1), same_direction=same).reset_index().rename(columns=str), f"exp4_{name}_directions")
    print("\n平均绝对贡献（RM），每列是一组参照员工，0 是原来那组\n",
          main.pivot(index="feature", columns="reference_set", values="mean_abs_rm").sort_values(0, ascending=False).round(1).to_string())
    print("\n排名\n", main.pivot(index="feature", columns="reference_set", values="rank").sort_values(0).to_string())
    print("\n换一批员工（重抽 600 人）时的 95% 区间和排名范围，原来那组参照\n",
          main[main.reference_set == 0].sort_values("rank")[["feature", "mean_abs_rm", "low95", "high95", "best_rank95", "worst_rank95"]].round(1).to_string(index=False))
    pairs["pair"] = pairs["first"]+" × "+pairs["second"]
    top = pairs[pairs.reference_set == 0].nsmallest(6, "rank").pair
    print("\n原来最大的六个交互\n", pairs[pairs.pair.isin(top)].pivot(index="pair", columns="reference_set", values="mean_abs_rm").sort_values(0, ascending=False).round(1).to_string())
    print(f"\n各类别的方向：{int(same.sum())}/{len(same)} 在六组参照下方向相同。不同的：\n", signs[~signs.same_direction].round(1).to_string(index=False))
    old = WEEK10.parent/"task9/feature_contributions.csv"
    if old.exists():
        t = pd.read_csv(old)
        t = t[(t.arm == arm) & (t["view"] == "selected")].groupby("feature").mean_abs_rm.first()
        if len(t):
            print("\n原来那组参照与 Week 10 已发表数字的最大差（主模型没换设置时应接近 0）：",
                  round(float((main[main.reference_set == 0].set_index("feature").mean_abs_rm-t).abs().max()), 6))
    print("重训与已保存预测的最大差（RM）：", max(float(np.load(file(name, arm, k, 0))["gap"]) for k in OUTER))
    print("\n结果在", PUBLIC)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="week10 是正式实验，exp1b 等是放宽范围后的结果")
    parser.add_argument("--arm", default=W.MAIN, help="主模型")
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2)-2)))
    o = parser.parse_args()
    run(o.name, o.arm, o.workers)
