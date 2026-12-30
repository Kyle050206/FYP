"""Run the fixed 72-curve pilot. Commit each completed job once and rebuild tables by key."""
import argparse, sys, os, time, json, subprocess, signal, shutil, fcntl
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
from pathlib import Path
import numpy as np
from .core import (OUT,REPORT,KEYS,GRID,STAMP,TOL,checkpoint,modelpath,pathhash,
                   metadata,check,write,dump,run_curve)

def validate(key,check_file=True):
    doc=json.loads(checkpoint(key).read_text())
    check(all(doc.get(k)==v for k,v in metadata(key).items()),f"Unexpected source or job in {key}")
    for c in ('mae','staged_vs_prefix_max_rm','staged_vs_prefix_mae_rm'):
        z=doc[c]
        check(len(z)==len(GRID) and np.isfinite(z).all() and min(z)>=0,"Malformed metrics")
        if c!="mae":check(max(z)<TOL,"Prefix check failed")
    check(doc['reload_identical'] and doc['column_order_equal'],"Sanity check")
    if check_file: check(pathhash(modelpath(key))==doc["model_sha256"],"Model file changed")
    return doc

def rebuild(keys):
    import pandas as pd
    rows=[]; pts=[]
    for q in sorted(keys):
        r=validate(q,False)
        short=dict((name,v) for name,v in r.items() if not isinstance(v,list))
        short.update(peak_prefix_error=max(r['staged_vs_prefix_max_rm']),peak_mae_error=max(r['staged_vs_prefix_mae_rm']),
                     checkpoint_bytes=checkpoint(q).stat().st_size)
        rows.append(short)
        pts.extend(dict(key=q,rounds=k,mae_rm=r["mae"][i],
                        max_prediction_gap_rm=r["staged_vs_prefix_max_rm"][i],mae_gap_rm=r["staged_vs_prefix_mae_rm"][i]) for i,k in enumerate(GRID))
    if rows:
        df=pd.DataFrame(rows)
        z=pd.DataFrame(pts)
        check(df.key.is_unique and not z.duplicated(['key','rounds']).any() and len(z)==len(keys)*51,"Duplicate or missing records")
        write(REPORT/'curves.csv',df.to_csv(index=False))
        write(REPORT/'staged_scores.csv',z.to_csv(index=False))
def power():
    if sys.platform=='darwin':
        return "AC Power" in subprocess.check_output(["/usr/bin/pmset","-g","batt"],text=True)
    return True

def child(k):
    log=OUT/"logs"/(k+".log");log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as fh:
        r=subprocess.run([sys.executable,'-B','-m','week10_f0_pilot.controller','--child',k],
                         stdout=fh,stderr=subprocess.STDOUT)
    check(r.returncode==0, k+" failed. See "+str(log))
    return k

def main(workers,interrupt_after=0):
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'signature').exists():check((OUT/'signature').read_text()==STAMP,'Source hash changed')
    else:write(OUT/'signature',STAMP)
    complete={k for k in KEYS if checkpoint(k).exists()}
    for k in complete: validate(k)
    rebuild(complete)
    start=time.time()
    began={k:(checkpoint(k).stat().st_mtime_ns,pathhash(checkpoint(k)),modelpath(k).stat().st_mtime_ns) for k in complete}
    print("Startup",os.getpid(),"verified",len(complete),"skip",sorted(complete) if len(complete)<10 else len(complete),flush=True)
    def order(k):
        j,arm,c=KEYS[k]
        i=list(KEYS).index(k)
        return (0 if arm.startswith('CatBoost') else 1,c,j,i)
    jobs=sorted(set(KEYS)-complete,key=order)
    if interrupt_after:
        check(interrupt_after==2 and not complete,"Only a clean 2-job interrupt test is allowed")
        jobs=['i1_XGBoost_raw_L2_d1','i1_LightGBM_raw_L1_d1']
    def report(status):
        ok=all((checkpoint(k).stat().st_mtime_ns,pathhash(checkpoint(k)),modelpath(k).stat().st_mtime_ns)==v for k,v in began.items())
        check(ok,"A finished job was modified")
        detail=dict(signature=STAMP,pid=os.getpid(),workers=workers,skipped=sorted(began),
             initial_files_unchanged=ok,status=status,finished=len(complete),jobs=72,
             start=start,elapsed_s=time.time()-start,updated=datetime.now().astimezone().isoformat())
        dump(OUT/'progress.json',detail)
        return detail
    report('running')
    with ThreadPoolExecutor(workers) as pool:
        active={}
        while active or jobs:
            if (OUT/'PAUSE').exists() or not power():
                if not active:
                    report('paused');return
            else:
                check(shutil.disk_usage(OUT).free>5*1024**3,"Insufficient disk space")
                while len(active)<workers and jobs:
                    k=jobs.pop(0);active[pool.submit(child,k)]=k
            if not active:break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for r in done:
                k=active.pop(r)
                check(r.result()==k,"Child mismatch")
                doc=validate(k)
                complete.add(k)
                print(len(complete),k,"curve_s=%.3f peak=%.1f MiB"%(doc['curve_s'],doc['peak_mib']),flush=True)
            rebuild(complete)
            report('running')
    if interrupt_after:
        item=report('deliberate_SIGINT')
        item["unmodified_files"]={k:[pathhash(checkpoint(k)),checkpoint(k).stat().st_mtime_ns,pathhash(modelpath(k)),modelpath(k).stat().st_mtime_ns] for k in complete}
        dump(OUT/'interrupt.json',item)
        print("Trigger SIGINT after",len(complete),"completed jobs",flush=True)
        signal.signal(signal.SIGINT,signal.SIG_DFL)
        os.kill(os.getpid(),signal.SIGINT)
    check(len(complete)==72,"Missing curves")
    state=report('complete')
    if len(began)==2:dump(OUT/'resume.json',state)

if __name__=='__main__':
    par=argparse.ArgumentParser()
    par.add_argument('--workers',default=6,choices=range(1,7),type=int)
    par.add_argument('--child',choices=list(KEYS))
    par.add_argument('--interrupt-after',default=0,type=int)
    a=par.parse_args()
    if a.child:
        check(not checkpoint(a.child).exists(),"Will not overwrite a committed job")
        run_curve(a.child)
    else:main(a.workers,a.interrupt_after)
