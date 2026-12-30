"""Run all inner curves, checkpointing each fit. Resume with the same command."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from week10_methods.data import check, load

from .engine import curve, transform
from .protocol import (
    BOOST,
    GRID,
    PRIVATE,
    SCOPES,
    N,
    freeze,
    inner_splits,
    save_json,
)


def name(job):
    scope, fold, arm, draw = job
    return f"s{scope}_i{fold}_{arm}_c{draw:02d}"


def location(job):
    return PRIVATE / "curves" / (name(job) + ".json")


def jobs():
    return [(s, j, a, c) for s in SCOPES for j in (1, 2, 3) for a in BOOST for c in range(1, N + 1)]


def complete(job, digest):
    file = location(job)
    if not file.exists():
        return False
    rec = json.loads(file.read_text())
    check(rec["protocol"] == digest and rec["job"] == list(job), "Wrong checkpoint")
    val = rec["mae"]
    check(len(val) == len(GRID) and np.isfinite(val).all() and min(val) > 0, "Invalid checkpoint")
    return True


def init_worker(spec, digest):
    global data, config, run_id, splits, limits
    limits = threadpool_limits(limits=1)
    data = load()
    config = spec
    run_id = digest
    splits = {(s, j): (t, v) for s in SCOPES for j, t, v in inner_splits(data, s)}


@lru_cache(maxsize=4)
def prepared(s, j, cat):
    t, v = splits[s, j]
    a, b, _ = transform(data.x, t, v, "CatBoost" if cat else "encoded")
    return a, b, data.y[t], data.y[v]


def calculate(job):
    s, j, arm, c = job
    family = arm.split("_")[0]
    params = config["parameters"][family][c - 1]
    start = time.perf_counter()
    a, b, y, u = prepared(s, j, family == "CatBoost")
    values = curve(a, b, y, u, arm, params)
    rec = dict(job=job, protocol=run_id, mae=values, seconds=time.perf_counter() - start)
    save_json(location(job), rec)
    return rec["seconds"]


def schedule(tasks, spec):
    # Mix fast and slow jobs early so every objective is exercised before the long tail.
    def order(job):
        s, j, arm, c = job
        f = arm.split("_")[0]
        cfg = spec["parameters"][f][c - 1]
        priority = 0 if (s == 1 and j == 1 and c == 1) else 1
        return (priority, (c - 1) // 4, j, SCOPES.index(s), (c - 1) % 4, BOOST.index(arm))

    return sorted(tasks, key=order)


def run(workers):
    import fcntl

    spec, digest = freeze()
    lock = (PRIVATE / "running.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    all_jobs = jobs()
    pending = schedule([job for job in all_jobs if not complete(job, digest)], spec)
    done = len(all_jobs) - len(pending)
    print(
        "protocol", digest, "done", done, "remaining", len(pending), "workers", workers, flush=True
    )
    start = time.monotonic()

    def progress(n):
        elapsed = time.monotonic() - start
        total = done + n
        status = dict(
            completed=total,
            planned=len(all_jobs),
            elapsed_since_resume_s=round(elapsed, 2),
            updated=datetime.now(timezone.utc).isoformat(),
            protocol=digest,
        )
        if n:
            status["rough_remaining_s"] = int(elapsed * (len(all_jobs) - total) / n)
        save_json(PRIVATE / "progress.json", status)
        print(status["updated"], total, "/", len(all_jobs), "elapsed", round(elapsed), flush=True)

    progress(0)
    if pending:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=init_worker, initargs=(spec, digest)
        ) as pool:
            refs = {pool.submit(calculate, j): j for j in pending}
            for n, fut in enumerate(as_completed(refs), 1):
                try:
                    fut.result()
                except BaseException:
                    print("failed", refs[fut], flush=True)
                    for item in refs:
                        item.cancel()
                    raise
                if n <= 12 or n % 24 == 0 or n == len(pending):
                    progress(n)
    check(all(complete(job, digest) for job in all_jobs), "Incomplete search")
    save_json(
        PRIVATE / "search_complete.json",
        dict(protocol=digest, trajectories=len(all_jobs), checkpoints=len(GRID)),
    )
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(args.workers > 0, "workers must be positive")
    run(args.workers)
