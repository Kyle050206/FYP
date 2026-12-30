"""PyCharm entry point. Verify saved results and refresh only the summary notebook."""
import base64
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-f0"
NOTEBOOK = ROOT/"notebook/week10_f0_baselines.ipynb"

def run():
    os.chdir(ROOT)
    if VENV.is_dir() and Path(sys.prefix).resolve()!=VENV.resolve():
        entry=VENV/"bin/python"
        if not entry.is_file():
            raise RuntimeError("Recreate the .venv-f0 Python environment before reviewing.")
        subprocess.run([str(entry),str(Path(__file__).resolve())],check=True,cwd=ROOT)
        return
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["MPLBACKEND"]="Agg"
    if VENV.is_dir():
        os.environ["MPLCONFIGDIR"]=str(VENV/"mpl")
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from week10_f0.data import PR,PUB,HERE,write,sha,dump
    from week10_f0.verify import validate
    print("Review only. No fit or selection is launched.",flush=True)
    if (PR/"linear_complete.json").exists() and (PR/"development_only.csv").exists():
        validate()
    else:
        print("Aggregate-only review. Private predictions are not present for row checks.")
    doc=nbformat.read(NOTEBOOK,as_version=4)
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv[0]=sys.executable
    runner=NotebookClient(doc,km=km,timeout=120,allow_errors=False,
              resources={"metadata":{"path":str(NOTEBOOK.parent)}})
    runner.execute(cleanup_kc=True)
    nbformat.validate(doc)
    images=[o["data"]["image/png"] for cell in doc.cells if cell.cell_type=="code"
            for o in cell.outputs if "image/png" in o.get("data",{})]
    if len(images)!=1:
        raise RuntimeError("Check the plot output before overwriting the saved notebook.")
    write(PUB/"linear_log_gain.png",base64.b64decode(images[0]))
    write(NOTEBOOK,nbformat.writes(doc)+"\n")
    files=[NOTEBOOK,Path(__file__).resolve(),ROOT/"requirements-week10-f0.txt",
           *HERE.glob("*.py"),HERE/"protocol_config.json",*PUB.glob("*.csv"),*PUB.glob("*.png")]
    dump(PUB/"review_manifest.json",{"scope":"F0 linear baselines and Week 5 appendix",
         "holdout_scored":False,"search_started_by_review":False,
         "sha256":{str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in sorted(files)}})
    print("Saved",NOTEBOOK,"and",PUB)

if __name__=="__main__":
    run()
