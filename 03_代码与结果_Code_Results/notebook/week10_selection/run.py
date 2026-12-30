"""Reproduce the study locally, with each stage in a separate process. Run from notebook/."""

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--start",
        choices=[
            "controls",
            "search",
            "select",
            "evaluate",
            "sensitivity",
            "diagnostics",
            "explain",
            "verify",
            "figures",
        ],
        default="controls",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use a positive worker count.")
    steps = [
        "controls",
        "search",
        "select",
        "evaluate",
        "sensitivity",
        "diagnostics",
        "explain",
        "verify",
        "figures",
        "release",
    ]
    env = os.environ.copy()
    for key in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "HIGHS_THREADS",
    ]:
        env[key] = "1"
    cwd = Path(__file__).resolve().parents[1]
    for step in steps[steps.index(args.start) :]:
        cmd = [sys.executable, "-u", "-m", "week10_selection." + step]
        if step in ["search", "evaluate", "sensitivity", "explain"]:
            n = min(args.workers, 3) if step == "explain" else args.workers
            cmd += ["--workers", str(n)]
        if step == "release":
            cmd += ["--seal"]
        print(datetime.now(timezone.utc).isoformat(), "Starting", step, flush=True)
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
    print("Development run complete.", flush=True)


if __name__ == "__main__":
    main()
