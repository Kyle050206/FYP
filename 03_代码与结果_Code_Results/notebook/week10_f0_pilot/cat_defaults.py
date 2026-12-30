"""Reproduce the iteration-dependent CatBoost default on the approved split."""
from .core import OUT,REPORT,cls,fit,rm,getfold,features,reload_model,modelpath,dump,check,TOL,KEYS,get_params,NOM,PR
import numpy as np
import pandas as pd

def inspect():
    key="i1_CatBoost_raw_L1_d1"
    j,arm,c=KEYS[key]
    tr,va,y,u=getfold(j)
    a,b,enc=features(tr,va,"CatBoost")
    model=reload_model(modelpath(key),"CatBoost")
    long=model.get_all_params()
    check(long["max_ctr_complexity"]==4,"Long horizon default")
    records=[]
    for k in (25,50,75,100,200):
        opt=get_params(arm,c)
        opt.pop("max_ctr_complexity")
        old=cls("CatBoost")(iterations=k,**opt).fit(a,y,cat_features=NOM)
        new=fit(arm,c,a,y,k)
        q=model.predict(b,ntree_end=k,thread_count=1)
        raw=old.predict(b,thread_count=1)
        exact=new.predict(b,thread_count=1)
        gap=float(max(abs(q-exact)))
        check(gap<TOL,"CatBoost direct mismatch after pinning")
        records.append(dict(rounds=k,short_default=old.get_all_params()["max_ctr_complexity"],
              long_run=long["max_ctr_complexity"],pinned=new.get_all_params()["max_ctr_complexity"],
              default_max_gap_rm=float(max(abs(q-raw))),pinned_max_gap_rm=gap,
              default_mae_gap_rm=float(abs(np.mean(abs(q-u))-np.mean(abs(raw-u)))),
              pinned_mae_gap_rm=float(abs(np.mean(abs(q-u))-np.mean(abs(exact-u))))))
    table=pd.DataFrame(records)
    table.to_csv(REPORT/'catboost_defaults.csv',index=False)
    print(table.to_string(index=False))

if __name__=="__main__":
    inspect()
