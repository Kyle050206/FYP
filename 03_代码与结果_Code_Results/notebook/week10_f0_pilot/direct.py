"""Independent refits. Only draws 1 and 2 inside outer training partition 1."""
import argparse, json, os, time, fcntl, sys
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
import pandas as pd
from .core import (OUT, REPORT, SRC, KEYS, ARMS, FAMILIES, TOL, GRID, STAMP, getfold,features,
                   check, pathhash, fit, rm, direct, reload_model, modelpath, check_at, dump, write,
                   metadata, sequence, rss, cls, get_params, NOM)
from .controller import validate, power

CODE=pathhash(Path(__file__))
STORE=OUT/'cold'
def schedule(mode,key):
    j,arm,c=KEYS[key]
    if mode=='all':
        return list(GRID)
    if mode=='rotate':
        return [r for i,r in enumerate(GRID) if (i+ARMS.index(arm))%6==2*(j-1)+c-1]
    if mode=='sample':
        return [25,50,75,100][(j+c-2)%4:(j+c-2)%4+1]+[200]
    raise ValueError('Unknown mode')

def validate_saved(res,key):
    check(res["code"]==CODE and all(res.get(k)==v for k,v in metadata(key).items()),"Invalid direct source")
    for k,entry in res["results"].items():
        check(int(k) in GRID and entry["n_validation"]==validate_saved_size(key), "Incorrect checkpoint")
        check(all(np.isfinite(float(z)) for z in entry.values()),"Invalid refit")
        check(0<=entry["max_prediction_gap_rm"]<TOL and 0<=entry["mae_gap_rm"]<TOL,"Failed comparison on disk")

def validate_saved_size(key):
    return 5850 if KEYS[key][0]==3 else 5851

def compare_sequence(key,mode):
    doc=validate(key)
    j,arm,c=KEYS[key];family=arm.split('_')[0]
    train,val,y,u=getfold(j)
    a,b,md=features(train,val,family)
    check(all(doc[k]==v for k,v in md.items()),'Encoding does not match')
    stored=reload_model(modelpath(key),family)
    if family=='LightGBM':
        from types import SimpleNamespace
        stored=SimpleNamespace(booster_=stored)
    requested=schedule(mode,key)
    targets={}
    for i,(k,raw) in enumerate(sequence(stored,b,family)):
        if k not in requested:continue
        p=rm(raw,arm)
        check(abs(np.mean(abs(p-u))-doc["mae"][i])<TOL,"Loaded stage disagrees with saved score")
        targets[k]=p
    del stored
    path=STORE/(key+".json")
    res=json.loads(path.read_text()) if path.exists() else dict(**metadata(key),code=CODE,results={})
    validate_saved(res,key)
    for k in requested:
        if str(k) in res['results']:continue
        if (OUT/"PAUSE").exists() or not power():return len(res['results'])
        clock=time.perf_counter()
        model=fit(arm,c,a,y,k)
        q=rm(direct(model,b,family),arm)
        seconds=time.perf_counter()-clock
        del model
        maximum,mae=check_at(targets[k],q,u)
        entry=dict(max_prediction_gap_rm=maximum,mae_gap_rm=mae,
                direct_mae_rm=float(np.mean(abs(q-u))),n_validation=len(u),seconds=seconds)
        res['results'][str(k)]=entry
        dump(path,res)
        check(maximum<TOL and mae<TOL,f'{key} round {k}: {maximum} {mae}')
        if k in (25,100,1000,2000,3000,4000,4800):
            print(datetime.now().astimezone().isoformat(timespec='seconds'),key,k,
                  'trees verified, max change',format(maximum,'.3g'),'RM',flush=True)
    return len(res['results'])

def consolidate(mode):
    rows=[]
    for key,(j,arm,c) in KEYS.items():
        fn=STORE/f'{key}.json'
        if not fn.exists():continue
        result=json.loads(fn.read_text())
        check(result["signature"]==STAMP and result["code"]==CODE,"Unexpected cold checkpoint")
        for k in schedule(mode,key):
            entry=result['results'].get(str(k))
            if entry:
                rows.append(dict(key=key,arm=arm,inner=j,draw=c,rounds=k,**entry))
    tab=pd.DataFrame(rows)
    if len(rows):
        check(not tab.duplicated(['key','rounds']).any(),"Duplicate short refits")
        write(REPORT/("direct_"+mode+".csv"),tab.to_csv(index=False))
    return tab

def run(mode,workers):
    STORE.mkdir(parents=True,exist_ok=True)
    lock=(STORE/'busy').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for key in KEYS:
        validate(key,False)
        cache=STORE/(key+'.json')
        if cache.exists(): validate_saved(json.loads(cache.read_text()),key)
    print("Started",datetime.now().astimezone().isoformat(timespec="seconds"),"pid",os.getpid(),flush=True)
    todo=[k for k in KEYS if not (STORE/(k+'.json')).exists() or
           any(str(v) not in json.loads((STORE/(k+'.json')).read_text())["results"] for v in schedule(mode,k))]
    costs={k:json.loads((OUT/"jobs"/(k+".json")).read_text())["fit_s"]*sum(schedule(mode,k))/4800 for k in KEYS}
    todo.sort(key=lambda k:-costs[k])
    expected=sum(len(schedule(mode,k)) for k in KEYS)
    print("Independent exact-length refits",mode,expected,"workers",workers,flush=True)
    t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active={}
        while active or todo:
            if power() and not (OUT/'PAUSE').exists():
                while len(active)<workers and todo:
                    key=todo.pop(0)
                    active[pool.submit(compare_sequence,key,mode)]=key
            if not active:break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for obj in done:
                print(active.pop(obj),obj.result(),round(time.perf_counter()-t0,1),flush=True)
            df=consolidate(mode)
            dump(STORE/'progress.json',dict(n=len(df),expected=expected,elapsed=time.perf_counter()-t0))
    df=consolidate(mode)
    if len(df)<expected:
        print("Paused",len(df),"/",expected)
        return
    check(len(df)==expected and df.max_prediction_gap_rm.max()<TOL and df.mae_gap_rm.max()<TOL,"Direct comparison")
    dump(STORE/(mode+'_done.json'),dict(count=len(df),signature=STAMP,mode=mode,elapsed=time.perf_counter()-t0,
        completed=datetime.now().astimezone().isoformat(timespec="seconds")))
    print('Verified',len(df),'actual fits',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['all','rotate','sample'])
    p.add_argument('--workers',type=int,choices=range(1,7),default=6)
    a=p.parse_args();run(a.mode,a.workers)
