"""From saved encoders and model files, verify the pilot on its original inner split.
No model is fitted. Public output contains counts and discrepancies only.
"""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .core import (OUT, REPORT, KEYS, STAMP, GRID, TOL, getfold, modelpath, reload_model,
                   sequence, check, rm, write, direct, check_at, pathhash, dump)
from .recipe import encode
from .controller import validate

def replay():
    events=[]
    files={}
    for j in (1,2,3):
        _,va,_,u=getfold(j)
        source=OUT/'encoders'/f'inner{j}.json'
        rule=json.loads(source.read_text())
        check(rule['inner']==j and rule['outer']==1, 'Encoder split')
        files[str(source.relative_to(OUT))]=pathhash(source)
        ready={}
        for key,(inner,arm,c) in KEYS.items():
            if inner!=j: continue
            family=arm.split('_')[0]
            if family not in ready:
                ready[family]=encode(va,family,rule)
            b=ready[family]
            doc=validate(key)
            path=modelpath(key)
            model=reload_model(path,family)
            files[str(path.relative_to(OUT))]=doc['model_sha256']
            if family=='LightGBM':
                model=SimpleNamespace(booster_=model)
            if family=='CatBoost':
                check(model.get_all_params()['max_ctr_complexity']==4, 'Unpinned CatBoost')
            for i,(k,p) in enumerate(sequence(model,b,family)):
                yhat=rm(p,arm)
                gap=abs(np.mean(abs(yhat-u))-doc['mae'][i])
                check(k==GRID[i] and gap<TOL,'Persisted model or encoder mismatch')
                events.append(dict(key=key,rounds=k,n_valid=len(u),mae_gap_rm=gap,
                                   n_negative=int(np.sum(yhat<0))))
            check(i+1==len(GRID),'Missing stages')
            # Iteration 4,800 must agree with the usual prediction API after a round trip.
            gap1,gap2=check_at(yhat,rm(direct(model,b,family),arm),u)
            check(max(gap1,gap2)<TOL,'Final stage mismatch')
            del model
        print("Replayed inner split",j,flush=True)
    frame=pd.DataFrame(events)
    check(len(frame)==3672 and not frame.duplicated(['key','rounds']).any(),'Restored table')
    check(len(files)==75,'Missing fitted model or encoder')
    dump(OUT/'replay_manifest.json',dict(signature=STAMP,sha256=files))
    write(REPORT/'replay.csv',frame.to_csv(index=False))
    print('Scores reproduced',len(frame),'max MAE gap',frame.mae_gap_rm.max(),
          'negative prediction count, summed across repeated checks',int(frame.n_negative.sum()))

if __name__=='__main__':
    replay()
