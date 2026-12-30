"""Start a script with the project's own .venv-f0 interpreter, one thread per fit."""
import os, sys, subprocess
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1]
ROOT = NOTEBOOK.parent
VENV = ROOT / ".venv-f0"

def start(script):
    python = VENV / "bin/python"
    if not python.is_file():
        raise SystemExit("找不到 .venv-f0/bin/python，请确认是在 FYP_Salary_Prediction 项目里运行。")
    if Path(sys.prefix).resolve() != VENV.resolve() or os.environ.get("PYTHONHASHSEED") != "0":
        os.environ.update(PYTHONHASHSEED="0", PYTHONPATH=str(NOTEBOOK), PYTHONDONTWRITEBYTECODE="1",
                          OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          VECLIB_MAXIMUM_THREADS="1")
        os.chdir(ROOT)
        os.execv(str(python), [str(python), "-B", "-u", str(Path(script).resolve()), *sys.argv[1:]])
    if sys.platform == "darwin":      # keep the Mac awake while this process is running
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
