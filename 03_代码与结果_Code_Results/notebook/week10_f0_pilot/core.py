"""Bounded Week 10 smoke test. No path to selection or the reserved partition."""
import hashlib, json, os, time, resource, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from week10_f0.data import (NOM, EDU, XCOL, BOOST, PR, PUB, P, CFG, HERE, S, check,
                            load, verify_columns, inner, digest, dump, write, sha)

SRC=Path(__file__).resolve().parent
OUT=PR/'pilot_v1'
REPORT=PUB/'pilot_v1'
GRID=(25,50,75,*range(100,4801,100))
FAMILIES=('CatBoost','XGBoost','LightGBM')
ARMS=tuple(f'{family}_{scale}_{loss}' for family in FAMILIES for scale in ('raw','log') for loss in ('L2','L1'))
KEYS={f'i{j}_{arm}_d{c}':(j,arm,c) for j in (1,2,3) for arm in ARMS for c in (1,2)}
TOL=1.e-8
check(P["holdout_access"] is False and not P["analysis"].get("use_holdout",False),"Wrong scope")
check(list(GRID)==P['search']['round_checkpoints'] and len(GRID)==51 and list(ARMS)==BOOST and len(KEYS)==72,"Wrong grid")
check(P["search"]["seed_fit"]==42,"Seed mismatch")
for family in FAMILIES:
    check([c["draw"] for c in P["candidates"][family][:2]]==[1,2],"Candidate order changed")
STAMP=sha(b"".join(path.read_bytes() for path in (CFG,HERE/'data.py',Path(__file__))))
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
def pathhash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()
def getfold(j):
    check(j in (1,2,3) and (PR/'development_only.csv').is_file(),"Require verified developer extract")
    d=load()
    _,a,b=next(p for p in inner(d,1) if p[0]==j)
    known=next(m for m in S["inner_splits"] if m["scope"]==1 and m["inner"]==j)
    check(not np.intersect1d(a,b).size and (d.fold[np.r_[a,b]]!=1).all(),"Outer fold not allowed")
    for pos,k in [(a,'train'),(b,'validation')]:
        check(digest(d.x.index[pos])==known[k+'_hash'] and len(pos)==known[k+'_n'],"Wrong membership")
    return d.x.iloc[a].copy(), d.x.iloc[b].copy(),d.y[a],d.y[b]
def features(train,valid,family):
    verify_columns(train);verify_columns(valid)
    check(set(train[EDU])==set(valid[EDU])=={1,2,3,4},"Education categories changed")
    if family=='CatBoost':
        a,b=train.copy(),valid.copy()
        for x in [a,b]:
            for col in NOM:x[col]=x[col].astype(str)
            x[EDU]=x[EDU].astype('int64')
        names=list(a)
        check(list(b)==names==XCOL and len(NOM)==7,"Nominal columns")
        for src,enc in [(train,a),(valid,b)]:
            for col in NOM:np.testing.assert_array_equal(enc[col],src[col].astype(str))
            for col in [EDU,'Age']:np.testing.assert_array_equal(enc[col],src[col])
        cats={c:sorted(str(v) for v in train[c].unique()) for c in NOM}
        method="native"
    else:
        check(family in FAMILIES[1:],"Invalid family")
        enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float64)
        enc.fit(train[NOM])
        cats={col:list(map(str,levels)) for col,levels in zip(NOM,enc.categories_)}
        for col,levels in zip(NOM,enc.categories_):
            np.testing.assert_array_equal(np.array(sorted(train[col].unique())),levels)
        def transform(x):
            n=[*enc.get_feature_names_out(NOM),EDU,'Age']
            z=np.column_stack([enc.transform(x[NOM]),x[[EDU,'Age']].to_numpy(float)])
            check(type(z) is np.ndarray and np.isfinite(z).all() and len(n)==len(set(n))==z.shape[1],"Dense schema")
            offset=0
            for col,lev in zip(NOM,enc.categories_):
                mask=x[col].to_numpy()[:,None]==lev[None,:]
                np.testing.assert_array_equal(mask,z[:,offset:offset+len(lev)])
                offset+=len(lev)
            np.testing.assert_array_equal(z[:,-2:],x[[EDU,'Age']].to_numpy(float))
            return np.ascontiguousarray(z),n
        a,names=transform(train)
        b,testnames=transform(valid)
        check(names==testnames,"Column order")
        method="dense_onehot"
    meta=dict(encoding=method,n_train=len(train),n_valid=len(valid),n_inputs=len(XCOL),
              n_nominal=len(NOM),width=len(names),ordered_education="1 2 3 4",column_order_equal=True,
              schema_sha256=sha(json.dumps([list(map(str,names)),cats],sort_keys=True).encode()),
              train_id_hash=digest(train.index),valid_id_hash=digest(valid.index),
              unseen_nominal_cells=sum(int((~valid[c].isin(train[c])).sum()) for c in NOM))
    return a,b,meta

def get_params(arm,c):
    family,scale,loss=arm.split("_")
    obj=P['analysis']['objectives'][family][loss]
    kw=P['candidates'][family][c-1]['params'].copy()
    if family=='CatBoost':
        # The unconstrained ≤100-tree default can be 1. Make it agree with the 4,800-tree run.
        kw.update(loss_function=obj,max_ctr_complexity=4,random_seed=42,thread_count=1,
                  allow_writing_files=False,verbose=False,use_best_model=False)
    elif family=='XGBoost':
        kw.update(objective=obj,tree_method='hist',random_state=42,n_jobs=1)
    else:
        kw.update(objective=obj,random_state=42,n_jobs=1,deterministic=True,
                  force_col_wise=True,zero_as_missing=False,verbosity=-1)
    return kw

def cls(family):
    if family=='CatBoost':
        from catboost import CatBoostRegressor
        return CatBoostRegressor
    if family=='XGBoost':
        from xgboost import XGBRegressor
        return XGBRegressor
    from lightgbm import LGBMRegressor
    return LGBMRegressor

def fit(arm,c,a,y,k):
    f,scale,_=arm.split('_')
    kw=get_params(arm,c)
    kw["iterations" if f=="CatBoost" else "n_estimators"]=k
    model=cls(f)(**kw)
    model.fit(a,np.log(y) if scale=="log" else y,**({"cat_features":NOM} if f=="CatBoost" else {}))
    if f=="CatBoost":
        check(model.get_cat_feature_indices()==[XCOL.index(q) for q in NOM] and model.feature_names_==XCOL,
              "CatBoost changed columns")
        check(model.get_all_params()['max_ctr_complexity']==4,"CatBoost complexity changed")
        actual=model.tree_count_
    elif f=="XGBoost":
        check(model.n_features_in_==a.shape[1],"Wrong XGBoost feature count")
        actual=model.get_booster().num_boosted_rounds()
    else:
        check(model.n_features_in_==a.shape[1],"Wrong LightGBM feature count")
        actual=model.booster_.current_iteration()
    check(actual==k, f"{arm} produced {actual} trees instead of {k}")
    return model

def rm(p,arm):
    raw=np.asarray(p,dtype=np.float64)
    pred=np.exp(raw) if "_log_" in arm else raw
    check(np.isfinite(pred).all(),"Nonfinite prediction")
    return pred
def direct(model,b,f,k=None):
    if f=="CatBoost":
        return model.predict(b,ntree_end=0 if k is None else k,thread_count=1)
    if f=="XGBoost":
        return model.predict(b,iteration_range=(0,k) if k else None)
    return model.booster_.predict(b,start_iteration=0,num_iteration=k,num_threads=1)

def sequence(model,b,f):
    if f=="CatBoost":
        # First four prefixes at 25-step intervals, then 100-step intervals.
        # Using only eval_period=25 and zip(grid,...) silently selects wrong rounds.
        for r,p in enumerate(model.staged_predict(b,ntree_end=4800,eval_period=25,thread_count=1),1):
            if 25*r in GRID:yield 25*r,p
    elif f=="XGBoost":
        from xgboost import DMatrix
        data=DMatrix(b,nthread=1)
        for k in GRID:
            yield k,model.get_booster().predict(data,iteration_range=(0,k))
    else:
        start=0
        values=np.zeros(len(b),np.float64)
        for k in GRID:
            values+=model.booster_.predict(b,start_iteration=start,num_iteration=k-start,raw_score=True,num_threads=1)
            yield k,values.copy()
            start=k

def check_at(x,y,u):
    check(x.shape==y.shape==u.shape,"Prediction shape")
    return float(np.max(np.abs(x-y))),float(abs(np.mean(abs(x-u))-np.mean(abs(y-u))))
def modelpath(key):
    f=KEYS[key][1].split('_')[0]
    return OUT/'models'/(key+dict(CatBoost='.cbm',XGBoost='.ubj',LightGBM='.txt')[f])
def dump_model(model,path,f):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial'+path.suffix)
    if f=='LightGBM':model.booster_.save_model(str(tmp))
    else:model.save_model(str(tmp))
    tmp.replace(path)
def reload_model(path,f):
    if f=="LightGBM":
        from lightgbm import Booster
        return Booster(model_file=str(path))
    obj=cls(f)(**({'n_jobs':1} if f=='XGBoost' else {'thread_count':1}))
    obj.load_model(str(path));return obj
def reloaded_predict(m,b,f,k=None):
    if f=="LightGBM":return m.predict(b,start_iteration=0,num_iteration=k,num_threads=1)
    return direct(m,b,f,k)
def metadata(key):
    j,arm,c=KEYS[key]
    return dict(key=key,outer=1,inner=j,arm=arm,draw=c,signature=STAMP)
def checkpoint(key):
    return OUT/'jobs'/f'{key}.json'
def run_curve(key):
    j,arm,c=KEYS[key]
    f=arm.split("_")[0]
    cls(f)
    train,valid,y,u=getfold(j)
    t0=time.perf_counter()
    a,b,encoding=features(train,valid,f)
    t1=time.perf_counter()
    model=fit(arm,c,a,y,GRID[-1])
    t2=time.perf_counter()
    points={}
    for k,r in sequence(model,b,f):
        p=rm(r,arm)
        points[k]=(p,float(np.mean(np.abs(p-u))))
    check(tuple(points)==GRID,"Incorrect sequence")
    t3=time.perf_counter()
    mem=rss()
    gaps=[];mae_gaps=[]
    for k,(p,_) in points.items():
        q=rm(direct(model,b,f,k),arm)
        gap,err=check_at(p,q,u)
        gaps.append(gap);mae_gaps.append(err)
    # Store models only for this engineering audit. Normal training needs the metrics alone.
    path=modelpath(key)
    last=direct(model,b,f)
    dump_model(model,path,f)
    m=reload_model(path,f)
    again=reloaded_predict(m,b,f)
    same=np.array_equal(last,again) and np.array_equal(rm(last,arm),rm(again,arm))
    check(same,"Model serialization changed predictions")
    doc=dict(**metadata(key),**encoding,prep_s=t1-t0,fit_s=t2-t1,score_s=t3-t2,curve_s=t3-t0,
             peak_mib=mem,pilot_peak_mib=rss(),model_bytes=path.stat().st_size,
             reload_identical=bool(same),model_sha256=pathhash(path),
             check_s=time.perf_counter()-t3,mae=[float(p[1]) for p in points.values()],
             staged_vs_prefix_max_rm=gaps,staged_vs_prefix_mae_rm=mae_gaps)
    check(max(gaps+mae_gaps)<TOL,f"Staged gap at {key} {max(gaps)} {max(mae_gaps)}")
    dump(checkpoint(key),doc)
    return key
