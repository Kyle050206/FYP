"""Experiment 6. What does each of the nine characteristics add to accuracy?

SHAP divides a prediction among the characteristics. It does not say how much the error would grow
without one of them. Here each characteristic is removed in turn and the model is trained again in
the same five outer folds, for the main model and for the additive log L1 equation. The settings of
the main model stay as chosen with all nine, so the results are an upper guide for characteristics
that new settings could partly replace. A small increase does not mean that a characteristic is
unrelated to pay, because the others can carry the same information.
"""
import json, time, os
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from week10_f0.linear import Design, solve_lad
from week10_f0_pilot import core
from . import wider_search as W
from .all_interactions import field
from .reference_check import records, saved_predictions, setting
from .base import *

LINEAR = "Linear_log_L1"
EDU = "Educational_Attainment"

def kept(train, family, name):
    """Column numbers of the encoded training matrix that do not belong to the removed characteristic."""
    owner = [c for c in core.NOM for _ in range(train[c].nunique())]+[EDU, "Age"]
    return np.array([i for i, c in enumerate(owner) if c != name]), len(owner)

def tree(name, arm, k, drop):
    d = records()
    family, scale, _ = arm.split("_")
    t, v = parts(d, k)
    kw, rounds = setting(name, arm, k)
    a, b, _ = core.features(d.x.iloc[t], d.x.iloc[v], family)
    if family == "CatBoost":
        a, b = (z.drop(columns=[drop] if drop else []) for z in (a, b))
        model = core.cls(family)(**kw, iterations=rounds)
        model.fit(a, np.log(d.y[t]) if scale == "log" else d.y[t], cat_features=[c for c in core.NOM if c != drop])
    else:
        keep, total = kept(d.x.iloc[t], family, drop)
        check(a.shape[1] == total, "Encoded columns")
        a, b = np.ascontiguousarray(a[:, keep]), np.ascontiguousarray(b[:, keep])
        model = W.train(arm, kw, a, d.y[t], rounds)
    return v, W.predict(model, b, arm, rounds)

def linear(k, drop):
    d = records()
    t, v = parts(d, k)
    main = Design.fit(d.x.iloc[t])
    a, terms, _ = main.apply(d.x.iloc[t])
    b = main.apply(d.x.iloc[v])[0]
    keep = [i for i, c in enumerate(terms) if c == "intercept" or field(c) != drop]
    beta, _, _ = solve_lad(a[:, keep], np.log(d.y[t]), np.ones(len(t)))
    return v, np.exp(b[:, keep] @ beta)

def file(task):
    return PRIVATE/"exp6_drop_one"/("_".join(str(q) for q in task)+".npz")

def work(task):
    name, arm, k, drop = task
    with threadpool_limits(limits=1):
        v, p = linear(k, drop) if arm == LINEAR else tree(name, arm, k, drop)
    path = file(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, rows=v, pred=p)
    part.replace(path)
    return task

def run(name, arm, workers):
    start = time.time()
    d = records()
    names = [None, *d.x.columns]
    tasks = [(name, a, k, c) for a in (arm, LINEAR) for k in OUTER for c in names]
    todo = [t for t in tasks if not file(t).exists()]
    print(f"共 {len(tasks)} 次训练，已完成 {len(tasks)-len(todo)} 次。", flush=True)
    W.spread(work, todo, workers, "去掉一个变量")
    saved = {arm: saved_predictions(d, name, arm), LINEAR: week10_predictions(d)[LINEAR].to_numpy()}
    rows, private = [], {"source_row_id": d.x.index}
    for a in (arm, LINEAR):
        pred = {}
        for c in names:
            pred[c] = np.full(len(d.y), np.nan)
            for k in OUTER:
                with np.load(file((name, a, k, c))) as f:
                    pred[c][f["rows"]] = f["pred"]
            check(np.isfinite(pred[c]).all(), "Missing predictions")
            private[f"{a}_without_{c}"] = pred[c]
        gap = float(np.max(abs(pred[None]-saved[a])))
        check(gap < 0.01, f"{a} 用全部九个变量重训的结果和保存的不一致，最大差 RM {gap}")
        base = scores(d, pred[None])
        rows.append(dict(model=a, removed="none", mae_rm=base["mae_rm"], rmse_rm=base["rmse_rm"], d10_mae_rm=base["d10_mae_rm"]))
        for c in names[1:]:
            s = scores(d, pred[c])
            q = compare(d, pred[c], pred[None])
            rows.append(dict(model=a, removed=c, mae_rm=s["mae_rm"], rmse_rm=s["rmse_rm"], d10_mae_rm=s["d10_mae_rm"], increase_rm=q["difference_rm"],
                             low95=q["low95"], high95=q["high95"], folds_worse_without=q["folds_second_better"]))
    table = save(rows, f"exp6_{name}_drop_one")
    save(private, f"exp6_{name}_predictions", private=True)
    print("\n去掉一个变量后的 MAE（RM），increase 是比九个都用时多出的误差\n",
          table.sort_values(["model", "increase_rm"], ascending=[False, False]).round(2).to_string(index=False))
    print(f"\n完成，用时 {(time.time()-start)/60:.0f} 分钟。结果在 {PUBLIC}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="week10 是正式实验，exp1b 等是放宽范围后的结果")
    parser.add_argument("--arm", default=W.MAIN, help="主模型")
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2)-2)))
    o = parser.parse_args()
    run(o.name, o.arm, o.workers)
