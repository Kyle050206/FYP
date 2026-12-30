"""Experiment 1. Was the Week 10 search range wide enough?

Week 10 chose the deepest XGBoost trees (7), the most LightGBM leaves (63) and nearly the most
CatBoost rounds (4,800). This run continues outward from those limits with new settings that were
drawn before any fit (settings.json) and allows 9,600 rounds. It keeps the original folds, inputs,
losses and rule: the lowest mean MAE in RM over three inner folds wins. The new settings compete
with the original 48. Outer folds are only scored after every inner choice is final.

Rule fixed in advance:
  * a range is wide enough when the best value lies inside it, or when the best setting away
    from the limit is less than RM 1 worse. Every tuned value of the winner is checked;
  * the winner of this wider search becomes the main model, whichever family it is.
The second point first said "only if XGBoost prefers a new setting, then all twelve specifications
are searched again". It was changed on 29 December before any result of this search was read.
Two additions were made after absolute error had been read, and both only add settings:
  * squared error is searched over the same range too, as the first version of the rule asked;
  * the range check is applied to every specification, not only the winner. LightGBM raw L1 failed
    it on all development records (scope 0), so six LightGBM settings continue outwards.
CatBoost still chose the round limit, but its last 1,200 rounds lowered the inner MAE by only
RM 0.20, so the limit was not raised again.
"""
import json, time, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from week10_f0_pilot import core
from .base import *

GRID = (25, 50, 75, *range(100, 9601, 100))
LAST = GRID[-1]
SETTINGS = json.loads((Path(__file__).with_name("settings.json")).read_text())
FAMILIES = ("XGBoost", "LightGBM", "CatBoost")
LOG_L1 = tuple(f"{f}_log_L1" for f in FAMILIES)
RAW_L1 = tuple(f"{f}_raw_L1" for f in FAMILIES)
ALL = tuple(f"{f}_{s}" for s in ("log_L1", "raw_L1", "log_L2", "raw_L2") for f in FAMILIES)
MAIN = "XGBoost_log_L1"
STEP = {"XGBoost": "max_depth", "LightGBM": "num_leaves", "CatBoost": None}

def params(arm, draw):
    """Week 10 fixed options (seed, objective, one thread) with the new tuning values."""
    family = arm.split("_")[0]
    fixed = core.get_params(arm, 1)
    for name in core.P["candidates"][family][0]["params"]:
        fixed.pop(name)
    return {**fixed, **next(s["params"] for s in SETTINGS[family] if s["draw"] == draw)}

def train(arm, kw, x, y, rounds):
    family, scale, _ = arm.split("_")
    model = core.cls(family)(**kw, **{"iterations" if family == "CatBoost" else "n_estimators": rounds})
    model.fit(x, np.log(y) if scale == "log" else y, **({"cat_features": core.NOM} if family == "CatBoost" else {}))
    return model

def stages(model, x, family):
    """Prediction on the training scale after each number of rounds in GRID."""
    if family == "CatBoost":
        for i, p in enumerate(model.staged_predict(x, ntree_end=LAST, eval_period=25, thread_count=1), 1):
            if 25*i in GRID:
                yield p
    elif family == "LightGBM":
        total, done = np.zeros(len(x)), 0
        for r in GRID:
            total = total + model.booster_.predict(x, start_iteration=done, num_iteration=r-done, raw_score=True, num_threads=1)
            done = r
            yield total
    else:
        # Continue from the previous checkpoint inside XGBoost, in its own single precision.
        # This gives exactly the numbers of a direct prediction from round 0.
        from xgboost import DMatrix
        booster, data, total, done = model.get_booster(), DMatrix(x, nthread=1), None, 0
        for r in GRID:
            if done:
                data.set_base_margin(total)
            total, done = booster.predict(data, iteration_range=(done, r), output_margin=True), r
            yield total

def predict(model, x, arm, rounds):
    return core.rm(core.direct(model, x, arm.split("_")[0], rounds), arm)

@lru_cache(maxsize=1)
def fold(k, j, family):
    d = sample()
    t, v = next((t, v) for i, t, v in inner(d, k) if i == j) if j else parts(d, k)
    a, b, _ = core.features(d.x.iloc[t], d.x.iloc[v], family)
    return a, b, d.y[t], d.y[v], v

def curve_file(job):
    k, j, arm, draw = job
    return PRIVATE / f"exp1_curves_v2/{arm}/s{k}_i{j}_d{draw}.json"

def curve(job):
    """One model fitted to 9,600 rounds and scored in RM at every checkpoint."""
    k, j, arm, draw = job
    start = time.time()
    family, kw = arm.split("_")[0], params(arm, draw)
    a, b, y, u, _ = fold(k, j, family)
    model = train(arm, kw, a, y, LAST)
    maes = []
    for raw in stages(model, b, family):
        p = core.rm(raw, arm)
        maes.append(float(np.mean(abs(p - u))))
    direct = float(np.mean(abs(predict(model, b, arm, LAST) - u)))
    check(len(maes) == len(GRID) and abs(maes[-1] - direct) < 1e-6,
          f"{job}: staged {maes[-1]!r} and direct {direct!r} differ")
    write(curve_file(job), json.dumps(dict(job=list(job), params=kw, grid=LAST, mae=maes, seconds=time.time()-start)))
    return job, time.time()-start

def saved(job):
    doc = json.loads(curve_file(job).read_text())
    check(doc["job"] == list(job) and doc["params"] == params(job[2], job[3]) and doc["grid"] == LAST,
          f"{curve_file(job)} 和现在的设置不一致")
    return doc["mae"]

def jobs(arms):
    out = [(k, j, arm, s["draw"]) for arm in arms for k in SCOPES for j in (1, 2, 3)
           for s in SETTINGS[arm.split("_")[0]]]
    order = {a: i for i, a in enumerate(arms)}
    return sorted(out, key=lambda q: (order[q[2]], SCOPES.index(q[0]), q[1], q[3]))

def outer_fit(task):
    """Refit one inner winner on the whole outer training set and predict the omitted fold."""
    k, arm, draw, rounds = task
    a, b, y, _, v = fold(k, 0, arm.split("_")[0])
    return k, arm, v, predict(train(arm, params(arm, draw), a, y, rounds), b, arm, rounds)

def spread(fn, tasks, workers, label):
    """Run every task. One failure does not stop the others; all failures are shown at the end."""
    start, results, failed = time.time(), [], []
    if not tasks:
        return results
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        waiting = {pool.submit(fn, t): t for t in tasks}
        for n, item in enumerate(as_completed(waiting), 1):
            if item.exception():
                failed.append(f"{waiting[item]}: {item.exception()!r}")
                print("出错，先继续跑其他的：", failed[-1], flush=True)
                if len(failed) >= 10:
                    raise SystemExit("出错太多，已停止。把上面的内容发给 Claude。")
            else:
                results.append(item.result())
            if n in (1, workers, 4*workers) or n % 50 == 0 or n == len(tasks):
                spent = time.time()-start
                print(f"{label} {n}/{len(tasks)}，已用 {spent/60:.1f} 分钟，按目前速度还要约 "
                      f"{spent/n*(len(tasks)-n)/60:.0f} 分钟", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if failed:
        raise SystemExit(f"{len(failed)} 个任务出错，其他结果已保存。把上面的内容发给 Claude。")
    return results

def choose(arms):
    """Inner folds only: best new setting, best original setting, and the better of the two."""
    old = pd.read_csv(WEEK10/"inner_choices.csv", float_precision="round_trip")
    old = old[old.plan == "primary"].set_index(["scope", "arm"])
    picks, levels = [], []
    for arm in arms:
        family = arm.split("_")[0]
        for k in SCOPES:
            best = {}
            for s in SETTINGS[family]:
                m = np.mean([saved((k, j, arm, s["draw"])) for j in (1, 2, 3)], axis=0)
                best[s["draw"]] = (float(m.min()), GRID[int(m.argmin())])
            draw = min(best, key=lambda q: (best[q][0], q))
            o = old.loc[(k, arm)]
            new = best[draw][0] < o.inner_mae_rm
            chosen = next(s["params"] for s in SETTINGS[family] if s["draw"] == draw) if new else json.loads(o.params)
            picks.append(dict(scope=k, arm=arm, original_inner_mae_rm=o.inner_mae_rm, new_inner_mae_rm=best[draw][0],
                gain_rm=o.inner_mae_rm-best[draw][0], new_setting_wins=new, draw=draw if new else int(o.draw),
                rounds=best[draw][1] if new else int(o.rounds),
                **{q: chosen.get(q) for q in ("learning_rate", "max_depth", "num_leaves", "depth", "min_child_weight",
                   "min_child_samples", "subsample", "colsample_bytree", "l2_leaf_reg")}))
            step = STEP[family]
            if step:
                for value in sorted({s["params"][step] for s in SETTINGS[family]}):
                    draws = [s["draw"] for s in SETTINGS[family] if s["params"][step] == value]
                    levels.append(dict(scope=k, arm=arm, parameter=step, value=value, settings=len(draws),
                                       best_inner_mae_rm=min(best[q][0] for q in draws)))
            else:
                for cap in (4800, 6000, 7200, 8400, 9600):
                    keep = [i for i, r in enumerate(GRID) if r <= cap]
                    levels.append(dict(scope=k, arm=arm, parameter="round_limit", value=cap, settings=len(best),
                        best_inner_mae_rm=min(float(np.mean([saved((k, j, arm, q)) for j in (1, 2, 3)], axis=0)[keep].min())
                                              for q in best)))
    return pd.DataFrame(picks), pd.DataFrame(levels)

def original_curves(arm):
    """Week 10 inner MAE of the 48 original settings at their best number of rounds."""
    family, column = arm.split("_")[0], "_".join(arm.split("_")[1:])
    out = []
    for k in SCOPES:
        g = pd.read_csv(WEEK10/f"paired_grid_s{k}.csv", float_precision="round_trip")
        g = g[g.family == family].reset_index(drop=True)
        g = g.loc[g.groupby("draw")[column].idxmin()]
        out.append(pd.DataFrame(dict(scope=k, draw=g.draw, rounds=g["rounds"], inner_mae_rm=g[column])))
    return pd.concat(out)

def union(arms):
    """Best inner MAE of every setting, original and new, for each scope. Inner folds only."""
    rows = []
    for arm in arms:
        family = arm.split("_")[0]
        for k in SCOPES:
            for s in SETTINGS[family]:
                m = np.mean([saved((k, j, arm, s["draw"])) for j in (1, 2, 3)], axis=0)
                rows.append(dict(arm=arm, scope=k, draw=s["draw"], source="wider", inner_mae_rm=float(m.min()),
                                 rounds=GRID[int(m.argmin())], cap=LAST, **s["params"]))
        given = {c["draw"]: c["params"] for c in core.P["candidates"][family]}
        for r in original_curves(arm).itertuples():
            rows.append(dict(arm=arm, scope=int(r.scope), draw=int(r.draw), source="original",
                             inner_mae_rm=r.inner_mae_rm, rounds=int(r.rounds), cap=4800, **given[int(r.draw)]))
    frame = pd.DataFrame(rows)
    old = pd.read_csv(WEEK10/"inner_choices.csv", float_precision="round_trip")
    old = old[old.plan == "primary"].set_index(["scope", "arm"]).inner_mae_rm
    best = frame[frame.source == "original"].groupby(["scope", "arm"]).inner_mae_rm.min()
    check(np.allclose(best, old.loc[best.index], atol=1e-6), "Original curves do not reproduce the Week 10 choices")
    return frame

# Limits that cannot be moved outwards.
NATURAL = {("subsample", 1.0), ("colsample_bytree", 1.0), ("min_child_weight", 1), ("max_depth", -1)}
TUNED = {"XGBoost": ("learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree"),
         "LightGBM": ("learning_rate", "num_leaves", "min_child_samples", "max_depth"),
         "CatBoost": ("learning_rate", "depth", "l2_leaf_reg")}

def edges(frame):
    """Every tuned value of the winner, checked against the limits of the whole search.

    A limit has to move outwards when the winner sits on it and the best setting away from that
    limit is at least RM 1 worse. RM 1 is a stopping line for the search, not a test. It is below
    the RM 2.9 half-width of the interval that could not separate XGBoost from LightGBM.
    """
    out = []
    for (arm, scope), part in frame.groupby(["arm", "scope"], sort=False):
        family, win = arm.split("_")[0], part.loc[part.inner_mae_rm.idxmin()]
        for name in TUNED[family]:
            v, low, high = part[name], part[name].min(), part[name].max()
            if name in ("learning_rate", "l2_leaf_reg"):          # outer tenth of the log range
                z = np.log(v/low)/np.log(high/low)
                side = "lower" if z[win.name] < .1 else "upper" if z[win.name] > .9 else ""
                away = z >= .1 if side == "lower" else z <= .9
            else:
                side = "lower" if win[name] == low else "upper" if win[name] == high else ""
                away = v != win[name]
            if (name, win[name]) in NATURAL:
                side = ""
            gain = part.inner_mae_rm[away].min()-win.inner_mae_rm if side else np.nan
            out.append(dict(arm=arm, scope=scope, parameter=name, lowest=low, highest=high, best_value=win[name],
                            at_limit=side, gain_over_inside_rm=gain, extend=bool(side and gain >= 1)))
        out.append(dict(arm=arm, scope=scope, parameter="rounds", lowest=GRID[0], highest=win.cap, best_value=win["rounds"],
                        at_limit="upper" if win["rounds"] == win.cap else "", gain_over_inside_rm=np.nan,
                        extend=bool(win["rounds"] == win.cap)))
    return pd.DataFrame(out)

def joint(frame):
    """Winner over all specifications in the frame, by the inner folds of each scope."""
    keep = ["scope", "arm", "source", "draw", "rounds", "inner_mae_rm"]
    top = frame.loc[frame.groupby(["scope", "arm"]).inner_mae_rm.idxmin(), keep]
    return top.sort_values(["scope", "inner_mae_rm"]).assign(rank=lambda q: q.groupby("scope").cumcount()+1)

def run(arms, name, workers):
    d = sample()
    todo = [q for q in jobs(arms) if not curve_file(q).exists()]
    print(f"共 {len(jobs(arms))} 条训练曲线，已完成 {len(jobs(arms))-len(todo)} 条，同时运行 {workers} 个进程。", flush=True)
    spread(curve, todo, workers, "训练曲线")
    picks, levels = choose(arms)
    save(picks, f"{name}_choices")                      # inner choices are written before any outer score
    save(levels, f"{name}_levels")
    settings = union(arms)
    save(settings[settings.scope == 0], f"{name}_all_settings")
    limits, ranking = save(edges(settings), f"{name}_range_check"), save(joint(settings), f"{name}_ranking")

    old = week10_predictions(d)
    pred = {a: old[a].to_numpy().copy() for a in arms}
    tasks = [(int(p.scope), p.arm, int(p.draw), int(p.rounds)) for p in picks.itertuples()
             if p.scope and p.new_setting_wins]
    for k, arm, v, p in spread(outer_fit, tasks, workers, "外折重训"):
        pred[arm][v] = p
    save(dict(source_row_id=d.x.index, fold=d.fold, **pred), f"{name}_predictions", private=True)
    keep = ("mae_rm", "rmse_rm", "r2", "bias_rm", "d10_mae_rm")
    table = save([dict(arm=a, search=s, **{c: scores(d, p)[c] for c in keep})
                  for a in arms for s, p in (("original", old[a].to_numpy()), ("wider", pred[a]))], f"{name}_scores")
    pairs = [dict(first=a+" original", second=a+" wider", **compare(d, old[a].to_numpy(), pred[a])) for a in arms]
    pairs += [dict(first="Linear_log_L1", second=a+" wider", **compare(d, old.Linear_log_L1.to_numpy(), pred[a]))
              for a in arms if a in LOG_L1]
    pairs += [dict(first=a+" wider", second=MAIN+" wider", **compare(d, pred[a], pred[MAIN]))
              for a in LOG_L1 if a in arms and a != MAIN and MAIN in arms]
    pairs = save(pairs, f"{name}_differences")

    print("\n外折成绩（单位 RM）\n", table.round(3).to_string(index=False))
    print("\n差距，正数表示 second 更准\n", pairs.iloc[:, :6].round(2).to_string(index=False))
    rule = np.full(len(d.y), np.nan)                    # the whole selection rule, including the choice of model
    for p in ranking[(ranking["rank"] == 1) & (ranking.scope > 0)].itertuples():
        at = d.fold == p.scope
        rule[at] = pred[p.arm][at]
    s = scores(d, rule)
    save([dict(model="selection_rule", **{c: s[c] for c in keep})], f"{name}_selection_rule")

    print("\n内层排名（scope 0 是全部开发数据）\n", ranking[ranking["rank"] <= 3].round(2).to_string(index=False))
    print(f"\n整个选择流程的外折 MAE：{s['mae_rm']:.2f}")
    print("\n停在边上的参数\n", limits[limits.at_limit != ""].round(3).to_string(index=False))
    if limits[limits.scope == 0].extend.any():
        print("\n结论：用全部开发数据选出的设置里，还有参数停在边上。把结果发给 Claude，判断要不要再补范围。")
    else:
        print("\n结论：用全部开发数据选出的设置，没有需要再往外扩的参数。范围可以定下来。")
    print("结果在", PUBLIC)

def timing():
    """One curve per family, to estimate the total time. Finished curves are kept."""
    for family in FAMILIES:
        heavy = max(SETTINGS[family], key=lambda s: s["params"].get(STEP[family] or "depth"))
        job = (1, 1, f"{family}_log_L1", heavy["draw"])
        if curve_file(job).exists():
            print(family, "已有结果，跳过")
        else:
            print(f"{family} 最慢的一类设置：{curve(job)[1]:.0f} 秒", flush=True)

def main(arms, name):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2)-2)))
    parser.add_argument("--timing", action="store_true")
    options = parser.parse_args()
    timing() if options.timing else run(arms, name, options.workers)
