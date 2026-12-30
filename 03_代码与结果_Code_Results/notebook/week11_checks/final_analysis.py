"""Repeats the Week 10 error analysis for the choices of the finished wider search.

Nothing is analysed differently. Task 8 (smearing, survey weights, identical records), Task 9 (deciles,
subgroups, matched pairs, Shapley values) and the figures are the original Week 10 programs. This file
gives them the new inner choices, the longer round grid and their own output folder. The Week 10
results are never written to.

--replay runs the same code with the original Week 10 choices and compares every table with the
published one, so that any difference caused by this file itself would be seen.
"""
import os, shutil, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from week10_f0_pilot import core
from week10_f0_study import common as C, models as fit, task7 as t7, task8 as t8
from . import wider_search as W
from . import base as B
from .base import check, parts, week10_predictions, OUTER, SCOPES

NEW = "final"                                  # folder names under results/week11_checks/v1
REPLAY = "final_replay"
WIDE_PLAN = dict(primary=None, original=(48, 4800), cap2400=None, cap4800=None)
STATE = dict(mode=None)
_params, _sequence, _plan, _grid = core.get_params, core.sequence, dict(C.PLAN), tuple(C.GRID)

def guard():
    free = shutil.disk_usage(B.PUBLIC.parent if B.PUBLIC.parent.exists() else C.ROOT).free/2**30
    if free < 3:
        raise SystemExit(f"只剩 {free:.1f} GB 空间，已停止。完成的部分都保留。")

def get_params(arm, c):
    return _params(arm, c) if c <= 48 else W.params(arm, c)

def sequence(model, b, family):
    yield from zip(W.GRID, W.stages(model, b, family))

def stem(k, s):
    arm, c, r = s
    known = {q["draw"] for q in W.SETTINGS[arm.split("_")[0]]} if arm in C.BOOST else set()
    check((arm in C.LIN and c == r == 0) or (arm in C.BOOST and (1 <= c <= 48 or c in known) and r in fit.GRID), "Invalid setting")
    return f"s{k}_{arm}_d{c:02}_r{r}"

def choices():
    return C.get(7, "inner_choices").to_dict("records")

def pool_map(fn, tasks, workers, on_done=None):
    guard()
    with ProcessPoolExecutor(max_workers=workers, initializer=install, initargs=(STATE["mode"],)) as pool:
        waiting = {pool.submit(fn, t): t for t in tasks}
        for n, job in enumerate(as_completed(waiting), 1):
            result = job.result()
            guard()
            if on_done:
                on_done(waiting[job], result)
            if n in (1, workers) or n % 10 == 0 or n == len(waiting):
                print(f"  {fn.__name__} {n}/{len(waiting)}", time.strftime("%H:%M"), flush=True)

def install(mode):
    """Point the Week 10 modules at the new choices and the new folder, in this process."""
    STATE["mode"] = mode
    C.PUBLIC, C.PRIVATE = B.PUBLIC/mode, B.PRIVATE/mode
    contract = dict(study=mode, settings=C.hashfile(Path(W.__file__).with_name("settings.json")), rounds=W.LAST, holdout_access=False)
    C.study_contract = lambda: contract
    fit.run_id = t7.run_id = lambda: C.signature(contract)
    t7.choices = choices
    modules = [C, t7, t8]
    try:
        from week10_f0_study import explain, task9
        modules += [explain, task9]
    except ImportError:                        # only in the test copy
        pass
    for m in modules:
        m.guard, m.pool_map = guard, pool_map
    wide = mode == NEW
    core.get_params, core.sequence = (get_params, sequence) if wide else (_params, _sequence)
    fit.GRID = tuple(W.GRID) if wide else _grid
    fit.stem = stem
    t7.PLAN = WIDE_PLAN if wide else _plan
    t7.JOINT = {p: "joint_"+p for p in t7.PLAN}
    t7.NAMES = [C.linear.MED, *C.ARMS, *t7.JOINT.values()]

# ---------- inner choices
def candidates(arm, k):
    """(draw, rounds, three inner MAEs) of every setting, original and new. Inner folds only."""
    old = OLD[k].loc[arm]
    grid = [c for c in old.columns if c.startswith("mae_")]
    for draw in sorted(old.index.get_level_values("draw").unique()):
        yield int(draw), [int(c[4:]) for c in grid], old.loc[draw].sort_index()[grid].to_numpy()
    for s in W.SETTINGS[arm.split("_")[0]]:
        yield s["draw"], list(W.GRID), np.array([W.saved((k, j, arm, s["draw"])) for j in (1, 2, 3)])

OLD = {}
def new_rows(name):
    """Same layout as inner_choices.csv of Week 10, for four search limits."""
    limits = dict(primary=(None, W.LAST), original=(48, 4800), cap2400=(None, 2400), cap4800=(None, 4800))
    ref = pd.read_csv(C.PUB/"linear_inner.csv", float_precision="round_trip")
    rows = []
    for k in SCOPES:
        OLD[k] = pd.read_csv(B.WEEK10/f"inner_curves_s{k}.csv", float_precision="round_trip").set_index(["arm", "draw", "inner"])
        block = ref[ref.scope == k].pivot(index="inner", columns="arm", values="mae_rm")
        best = {}
        for arm in C.BOOST:
            for draw, grid, z in candidates(arm, k):
                check(z.shape == (3, len(grid)) and np.isfinite(z).all(), "Missing inner score")
                m = z.mean(axis=0)
                for plan, (draws, cap) in limits.items():
                    if draws and draw > draws:
                        continue
                    ok = [i for i, r in enumerate(grid) if r <= cap]
                    i = ok[int(m[ok].argmin())]
                    found = (float(m[i]), grid[i], draw, z[:, i])
                    if (plan, arm) not in best or found[:3] < best[plan, arm][:3]:
                        best[plan, arm] = found
        for plan, (draws, cap) in limits.items():
            part = []
            for arm in C.ARMS:
                if arm in C.LIN:
                    z = block[arm].to_numpy(); value, r, c = float(np.mean(z)), 0, 0
                else:
                    value, r, c, z = best[plan, arm]
                part.append(dict(scope=k, plan=plan, arm=arm, draw=c, rounds=r, inner_mae_rm=value, inner1_rm=z[0], inner2_rm=z[1],
                                 inner3_rm=z[2], at_lower=r == W.GRID[0], at_upper=r == cap, params=C.canonical(get_params(arm, c) if c else {})))
            win = min(part, key=lambda q: (q["inner_mae_rm"], C.ARMS.index(q["arm"])))
            for q in part:
                q["joint"] = q is win
            rows += part
    frame = pd.DataFrame(rows)
    # The two programs must agree on every choice, and on the Week 10 choices for the original limits.
    mine = frame[frame.plan == "primary"].set_index(["scope", "arm"])
    theirs = pd.read_csv(B.PUBLIC/f"{name}_choices.csv", float_precision="round_trip").set_index(["scope", "arm"])
    check(len(theirs) == len(C.BOOST)*len(SCOPES), "先跑完十二组的实验 1c")
    at = mine.loc[theirs.index]
    # Draw 109 repeats draw 9 with more rounds, so the two are the same model when they stop at the same round.
    same_model = [C.canonical(get_params(arm, int(p))) == C.canonical(get_params(arm, int(q))) for (_, arm), p, q in zip(theirs.index, at.draw, theirs.draw)]
    check(all(same_model) and (at["rounds"] == theirs["rounds"]).all(), "Choices differ from the wider search")
    week = published_choices(); week = week[week.plan == "primary"].set_index(["scope", "arm"])
    same = frame[frame.plan == "original"].set_index(["scope", "arm"]).loc[week.index]
    check((same.draw == week.draw).all() and (same["rounds"] == week["rounds"]).all() and np.allclose(same.inner_mae_rm, week.inner_mae_rm, atol=1e-6),
          "Original limits do not give the Week 10 choices")
    return frame

def published_choices():
    return pd.read_csv(B.WEEK10/"inner_choices.csv", float_precision="round_trip")

def predictions(d, name):
    if name is None:
        return week10_predictions(d)
    frame = pd.read_csv(B.PRIVATE/f"{name}_predictions.csv", float_precision="round_trip").set_index("source_row_id")
    return frame.loc[d.x.index]

# ---------- Task 7 for the new choices
def score(name, workers):
    d = C.sample()
    table = published_choices() if name is None else new_rows(name)
    C.table(7, "inner_choices", table)
    rows = choices()
    C.table(7, "joint_selections", table[table.joint])
    selected = fit.choose(rows, 0)
    # Models are refitted and stored only where a later step needs them. All other predictions exist already.
    keep = sorted({(k, fit.choose(rows, k, arm=selected[0])) for k in OUTER} | {(k, fit.choose(rows, k, p)) for k in OUTER for p in t7.PLAN})
    print(f"主模型：{selected}。需要重训并保存 {len(keep)+1} 个模型。", flush=True)
    registry = []
    def note(job, info):
        k, s = job
        registry.append(dict(fold=k, model_id=info["label"], role=info["role"], arm=s[0], draw=s[1], rounds=s[2], fit_n=info["n_train"],
            reload_gap_rm=info["reload_gap_rm"], trim_gap_rm=info["trim_gap_rm"], model_sha256=info["files"][info["filename"]],
            encoder_sha256=info["files"]["encoder.json"]))
    pool_map(fit.fit_job, [*keep, (0, selected)], workers, note)
    ready, preds = predictions(d, name), t7.archived_linear(d)
    preds.update({a: ready[a].to_numpy().copy() for a in C.BOOST})
    preds.update({n: np.full(len(d.y), np.nan) for n in t7.JOINT.values()})
    trace, gap = [], 0.
    for k in OUTER:
        t, v = parts(d, k)
        for plan, label in t7.JOINT.items():
            s = fit.choose(rows, k, plan)
            preds[label][v] = fit.heldout(fit.folder(k, s), s, v)
            trace.append(dict(fold=k, plan=plan, model_id=fit.stem(k, s), arm=s[0], draw=s[1], rounds=s[2],
                              same_as_primary=s == fit.choose(rows, k), validation_n=len(v), train_n=len(t)))
        for s in {fit.choose(rows, k, arm=selected[0]), fit.choose(rows, k)}:
            p = fit.heldout(fit.folder(k, s), s, v)
            gap = max(gap, float(np.max(abs(p-preds[s[0]][v]))))
            preds[s[0]][v] = p
    check(gap < 1e-6, f"重训的模型和实验 1c 的预测不同，最大差 RM {gap}")
    check(set(preds) == set(t7.NAMES) and np.isfinite(list(preds.values())).all(), "Predictions incomplete")
    C.table(7, "oof", dict(source_row_id=d.x.index.to_numpy(), fold=d.fold, **preds), private=True)
    metrics, gains, pairs = t7.summaries(d, t7.aligned(d))
    C.table(7, "pooled_scores", metrics[metrics.fold == 0]); C.table(7, "fold_scores", metrics[metrics.fold != 0])
    C.table(7, "scale_loss_contrasts", gains); C.table(7, "paired_mae", pairs)
    C.table(7, "fold_spread", pairs[pairs.fold != 0].groupby(["first", "second"]).first_minus_second_mae_rm.agg(
        min_gap_rm="min", max_gap_rm="max", folds_first_better=lambda z: (z < 0).sum(), tied_folds=lambda z: (z == 0).sum()).reset_index())
    C.table(7, "joint_trace", trace)
    C.table(7, "model_index", sorted(registry, key=lambda r: r["model_id"]))
    C.put(C.out(7)/"development_refit.json", dict(arm=selected[0], draw=selected[1], rounds=selected[2], model_id=fit.stem(0, selected),
          source="Full-development inner selection", validation_score=None, params=core.get_params(*selected[:2])))
    files = [C.local(7)/"oof.csv", *[p for k, s in [*keep, (0, selected)] for p in fit.archive_paths(fit.folder(k, s))]]
    C.seal(7, dict(development_rows=len(d.y), model_count=len(registry), refit_arm=selected[0], max_refit_gap_rm=gap,
                   code=C.hashfile(Path(t7.__file__)), model_code=fit.version()), files)

def compare_published():
    """Replay only: largest numeric difference between each table and its Week 10 original."""
    rows = []
    for n in (7, 8, 9):
        for file in sorted(C.out(n).glob("*.csv")):
            old = C.PUB/f"study_v1/task{n}"/file.name
            if not old.exists() or file.stem == "model_index":
                continue
            a, b = (pd.read_csv(f, float_precision="round_trip") for f in (file, old))
            shared = [c for c in a if c in b and "sha" not in c and "hash" not in c]
            if len(a) != len(b):
                rows.append(dict(task=n, table=file.stem, rows=len(a), largest_difference=np.inf, text_equal=False)); continue
            num = [c for c in shared if pd.api.types.is_numeric_dtype(a[c]) and a[c].dtype != bool]
            gap = max((float(np.nanmax(abs(a[c].to_numpy(float)-b[c].to_numpy(float)))) for c in num if a[c].notna().any()), default=0.)
            rows.append(dict(task=n, table=file.stem, rows=len(a), largest_difference=gap,
                             text_equal=all(a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str)) for c in shared if c not in num)))
    frame = B.save(rows, "final_replay_check")
    print("\n重放与 Week 10 已发表表格的最大差\n", frame.to_string(index=False), flush=True)
    good = bool((frame.largest_difference < 1e-6).all() and frame.text_equal.all())
    print("结论：" + ("每张表都和 Week 10 一致，程序没有改变分析方法。" if good else "有不一致，把上面的表发给 Claude。"))

def run(name, workers):
    mode = REPLAY if name is None else NEW
    install(mode)
    start = time.time()
    for n in (7, 8, 9):
        if (C.out(n)/"PASS.json").exists():
            C.verified(n); print(f"第 {n} 步已完成，跳过。", flush=True); continue
        print(f"第 {n} 步开始", time.strftime("%H:%M"), flush=True)
        if n == 7:
            score(name, workers)
        else:
            from importlib import import_module
            import_module(f"week10_f0_study.task{n}").run(workers)
        C.verified(n)
    if name is None:
        compare_published()
    print(f"全部完成，用时 {(time.time()-start)/60:.0f} 分钟。结果在 {C.PUBLIC}", flush=True)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="exp1c", help="已经跑完十二组的放宽范围实验")
    parser.add_argument("--replay", action="store_true", help="用 Week 10 原来的选择重放一次，检查程序")
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2)-2)))
    o = parser.parse_args()
    run(None if o.replay else o.name, o.workers)
