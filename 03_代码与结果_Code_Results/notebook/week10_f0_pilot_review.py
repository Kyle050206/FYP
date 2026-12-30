"""PyCharm: check aggregate tables and refresh the executed pilot notebook.
No call to any fitting function, survey archive or private model directory.
"""
import base64
import os
import sys
import subprocess
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
VENV=ROOT/'.venv-f0'
SCRIPT=Path(__file__).resolve()
BOOK=ROOT/'notebook/week10_f0_pilot.ipynb'
PUBLIC=ROOT/'results/week10_f0/v1/public/pilot_v1'
META=PUBLIC/'review_manifest.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run():
    os.chdir(ROOT)
    if VENV.is_dir() and Path(sys.prefix).resolve()!=VENV.resolve():
        subprocess.run([str(VENV/'bin/python'),str(SCRIPT)],cwd=ROOT,check=True)
        return
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        os.environ[key]='1'
    os.environ['MPLBACKEND']='Agg'
    if VENV.is_dir():os.environ['MPLCONFIGDIR']=str(VENV/'mpl')
    import nbformat
    from jupyter_client import KernelManager
    from nbclient import NotebookClient
    from week10_f0.data import write,dump
    print('Opening engineering checks only. No training or scoring.',flush=True)
    if META.exists():
        previous=json.loads(META.read_text())
        for filename,expected in previous['source_evidence'].items():
            if sha(ROOT/filename)!=expected:
                raise ValueError('Saved evidence changed: '+filename)
    doc=nbformat.read(BOOK,as_version=4)
    km=KernelManager(kernel_name='python3', transport='ipc', ip=f'/tmp/fyp6-{os.getpid()}')
    km.kernel_spec.argv[0]=sys.executable
    runner=NotebookClient(doc,km=km,timeout=120,allow_errors=False,
                       resources={'metadata':{'path':str(BOOK.parent)}})
    runner.execute(cleanup_kc=True)
    nbformat.validate(doc)
    pics=[o['data']['image/png'] for c in doc.cells if c.cell_type=='code'
          for o in c.outputs if 'image/png' in o.get('data',{})]
    if len(pics)!=1:raise RuntimeError('Expected one timing figure')
    plot=PUBLIC/'curve_time.png'
    write(plot,base64.b64decode(pics[0]))
    write(BOOK,nbformat.writes(doc)+'\n')
    if not (PUBLIC/"approval_all.json").exists():
        print("Progress notebook saved. Independent verification is still pending.")
        return
    src=BOOK.parent/'week10_f0_pilot'
    frozen=BOOK.parent/'week10_f0'
    files=[frozen/'__init__.py',frozen/'data.py',frozen/'protocol_config.json',ROOT/'requirements-week10-f0.txt',
           *src.glob('*.py'),*PUBLIC.glob('*.csv'),*[f for f in PUBLIC.glob('*.json') if f!=META]]
    views=[SCRIPT,BOOK,plot,BOOK.parent/"run_task6.py",ROOT/".run/Task_6_Run_3672_checks.run.xml",ROOT/'.run/FYP_Week10_Pilot_Review.run.xml']
    def hashes(paths):
        return {str(f.relative_to(ROOT)):sha(f) for f in sorted(paths)}
    dump(META,dict(source_evidence=hashes(files),views=hashes(views),
         pilot_only=True,outer_validation_scored=False,holdout_access=False))
    print('Notebook validated and saved',BOOK,flush=True)
    print('Tables and plot',PUBLIC)

if __name__=='__main__':run()
