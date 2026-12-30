"""PyCharm: right-click this file and choose Run. --check only verifies saved inputs.
Only the authorised 72 inner curves are checked. Nothing here fits a search or a test set.
"""
from pathlib import Path
import argparse
import contextlib
import datetime
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV = ROOT / ".venv-f0"
PY = VENV / "bin/python"
PRIVATE = ROOT / "results/week10_f0/v1/private/pilot_v1"
PUBLIC = ROOT / "results/week10_f0/v1/public/pilot_v1"
TOTAL = 3672


def setup():
    if not PY.is_file():
        raise SystemExit("Missing .venv-f0/bin/python. Check the project location.")
    os.chdir(ROOT)
    os.environ.update(PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      MPLCONFIGDIR=str(VENV / "mpl"), MPLBACKEND="Agg")
    if Path(sys.prefix).resolve() != VENV.resolve() or os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(str(PY), [str(PY), "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def progress():
    return sum(len(read(p)["results"]) for p in (PRIVATE/"cold").glob("i*.json"))


def show():
    print(f"{datetime.datetime.now():%H:%M:%S}   独立核验进度  {progress():,} / 3,672"
          "   （各点耗时不同）", flush=True)


def monitor(done):
    while not done.wait(60):
        show()


def preflight():
    from week10_f0_pilot import core, direct
    from week10_f0_pilot.controller import validate
    from week10_f0_pilot.core import check
    if not (PUBLIC/"approval_main.json").exists():
        raise SystemExit("主曲线尚未全部通过，请先检查主曲线进度。")
    state = read(PUBLIC/"approval_main.json")
    check(state["fit_signature"] == core.STAMP and state["main_curves"] == len(core.KEYS) == 72,
          "Incorrect pilot or source version")
    check(state["checkpoints"] == len(core.GRID)*len(core.KEYS) == TOTAL and
          state["all_72_reloaded"] and not state["outer_scored"] and not state["holdout_scored"],
          "Expected the original 72-curve audit")
    check(core.OUT == PRIVATE and core.REPORT == PUBLIC and core.TOL == 1e-8, "Scope mismatch")
    check((PRIVATE.parent / "development_only.csv").is_file(), "Missing development-only extract")
    for j in (1, 2, 3):
        core.getfold(j)
    for key in core.KEYS:
        validate(key)
        saved = direct.STORE / (key+".json")
        if saved.is_file():
            direct.validate_saved(read(saved), key)
    print("主曲线 72/72 已校验，范围为外折 1 的三个内折、前两套参数。", flush=True)
    show()


@contextlib.contextmanager
def keep_awake():
    helper = None
    if sys.platform == "darwin":
        helper = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        if helper is not None and helper.poll() is None:
            helper.terminate()
            helper.wait()


def finish():
    from week10_f0_pilot import review, recipe, replay
    import week10_f0_pilot_review as notebook
    if not (PUBLIC/"review_manifest.json").exists():
        if not (PUBLIC/"encoder_restore.csv").exists():
            recipe.audit()
        if not (PUBLIC/"replay.csv").exists() or not (PRIVATE/"replay_manifest.json").exists():
            replay.replay()
        review.review("all")
    notebook.run()
    state = read(PUBLIC/"approval_all.json")
    if (state["cold_fits"] != TOTAL or state["min_checkpoints_per_arm"] != 51 or
            not (0 <= state["cold_gap_rm"] < 1e-8 and 0 <= state["cold_mae_gap_rm"] < 1e-8)):
        raise RuntimeError("The independent comparison did not pass.")
    print("\nTASK 6 PASS | 3672/3672 | 任务六核验通过", flush=True)
    print(f"预测最大差 {state['cold_gap_rm']:.4g} RM；MAE 最大差 {state['cold_mae_gap_rm']:.4g} RM")
    print("Notebook", HERE/"week10_f0_pilot.ipynb")
    print("结果目录", PUBLIC)
    print("程序已结束。未启动正式搜索，未评估 Test。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only preflight, no training")
    parser.add_argument("--workers", type=int, choices=range(1,7), default=6)
    args = parser.parse_args()
    setup()
    if args.check:
        preflight()
        print("CHECK ONLY | 只检查已有文件，没有启动训练。")
        return
    if not PRIVATE.is_dir():
        raise SystemExit("Missing private pilot results.")
    with (PRIVATE/"manual_run.lock").open("a") as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("已有一个任务六窗口在运行。本次不会重复启动。")
            return
        preflight()
        from week10_f0_pilot import controller, direct
        if progress() < TOTAL:
            if not controller.power():
                print("已暂停。请接通电源后重新 Run 这个文件。")
                return
            marker = PRIVATE/"PAUSE"
            if marker.exists() and marker.read_text().strip() != "manual_run_handoff_20261215":
                print("检测到另一个暂停请求，未启动。请先检查 PAUSE 标记。")
                return
            if shutil.disk_usage(PRIVATE).free < 1024**3:
                raise SystemExit("剩余磁盘空间不足 1 GiB，未启动。")
            if marker.is_file() and marker.read_text().strip() == "manual_run_handoff_20261215":
                marker.unlink()  # Release only the handoff marker when the user chooses Run.
            print(f"开始独立核验，使用 {args.workers} 个并行进程。每个检查点自动保存。", flush=True)
            done = threading.Event()
            tracker = threading.Thread(target=monitor, args=(done,), daemon=True)
            with keep_awake():
                tracker.start()
                try:
                    direct.run("all", args.workers)
                finally:
                    done.set()
                    tracker.join()
            show()
        if progress() != TOTAL:
            print("进度已保存。接通电源后，重新 Run 这个文件可以断点续跑。")
            return
        finish()


if __name__ == "__main__":
    main()

