"""Paired unpenalised regressions and training-only retransformation."""
import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from .data import (P, PR, PUB, CFG, HERE, NOM, EDU, LIN, SCOPES, load, verify_columns,
                   parts, inner, scores, check, save, dump, sha)

MED = "Training_median"
GLOB = "OLS_log_global_Duan"
COND = "OLS_log_conditional"
ROWS = [MED,*LIN,GLOB,COND]

@dataclass
class Design:
    mean: float
    levels: dict

    @classmethod
    def fit(cls,x):
        verify_columns(x)
        return cls(float(x.Age.mean()),{c:sorted(x[c].unique()) for c in NOM})

    def apply(self,x):
        verify_columns(x)
        a=(x.Age.to_numpy(float)-self.mean)/10
        cols={"intercept":np.ones(len(x)), "age_decades":a,"age_squared":a*a}
        for k in [2,3,4]:
            cols[f"education_ge_{k}"]=x[EDU].ge(k).to_numpy(float)
        missed=0
        for c in NOM:
            levels=self.levels[c]
            missed+=int((~x[c].isin(levels)).sum())
            for cat in levels[1:]:
                cols[f"{c}={cat}"]=x[c].eq(cat).to_numpy(float)
        return np.column_stack(list(cols.values())),list(cols),missed

def solve_lad(x,y,w):
    fit=linprog(y,A_eq=x.T,b_eq=np.zeros(x.shape[1]),
                bounds=np.column_stack([-w,w]),method="highs-ds")
    check(fit.success,fit.message)
    beta=fit.eqlin.marginals
    gap=abs(np.dot(w,abs(y-x@beta))+fit.fun)/len(y)
    dual_error=max(abs(x.T@fit.x))
    check(gap<1e-6 and dual_error<1e-5,"Median regression optimum")
    return beta,float(gap),float(dual_error)

@dataclass
class Fit:
    design: Design
    beta: np.ndarray
    arm: str

    def predict(self,x):
        val=self.design.apply(x)[0]@self.beta
        return np.exp(val) if "_log_" in self.arm else val

def regress(d,t,v,arms=LIN,weighted=False):
    design=Design.fit(d.x.iloc[t])
    a,terms,_=design.apply(d.x.iloc[t])
    b,_,unseen=design.apply(d.x.iloc[v])
    y=d.y[t]
    w=d.w[t]/d.w[t].mean() if weighted else np.ones(len(t))
    z=np.sqrt(w)[:,None]
    ols,_,rank,s=np.linalg.lstsq(a*z,np.c_[y,np.log(y)]*z,rcond=None)
    check(rank==a.shape[1],"Deficient design")
    info=dict(n_train=len(t),n_eval=len(v),columns=a.shape[1],rank=rank,
              condition_number=float(s[0]/s[-1]),unseen_cells=unseen,center=design.mean)
    estimates={}; models={}
    for arm in arms:
        log="_log_" in arm
        if arm.endswith("L2"):
            beta=ols[:,int(log)]
        else:
            beta,gap,err=solve_lad(a,np.log(y) if log else y,w)
            info[arm+"_gap"]=gap
            info[arm+"_stationarity"]=err
        models[arm]=Fit(design,beta,arm)
        f=b@beta
        estimates[arm]=np.exp(f) if log else f
        check(np.isfinite(estimates[arm]).all(),"Invalid linear predictions")
    return models,estimates,info,terms

def factors(y,pred):
    check(min(pred)>0 and np.isfinite(pred).all(),"Invalid calibration")
    q=np.log(pred)
    cuts=np.quantile(q,[.2,.4,.6,.8])
    group=np.searchsorted(cuts,q,side="right")
    res=y/pred
    g=float(res.mean())
    ok=len(np.unique(cuts))==4 and len(np.unique(group))==5
    f=[float(res[group==i].mean()) for i in range(5)] if ok else [g]*5
    return dict(global_factor=g,cuts=cuts.tolist(),factors=f,fallback=not ok)

def correct(pred,fit):
    g=np.searchsorted(fit["cuts"],np.log(pred),side="right")
    return pred*fit["global_factor"],pred*np.array(fit["factors"])[g]

def fingerprint():
    return {file:sha((HERE/file).read_bytes()) for file in
            ["data.py","linear.py","protocol_config.json"]}

def run():
    d=load(audit=True)
    pred={name:np.full(len(d.y),np.nan) for name in ROWS}
    inner_scores=[];details=[];factors_out=[];coefs=[];metrics=[]
    for k in SCOPES:
        t,o=parts(d,k)
        cv=np.full(len(d.y),np.nan)
        for j,a,b in inner(d,k):
            _,ps,info,_=regress(d,a,b)
            details.append(dict(scope=k,inner=j,**info))
            cv[b]=ps["Linear_log_L2"]
            for name,p in ps.items():
                inner_scores.append(dict(scope=k,inner=j,arm=name,mae_rm=np.mean(abs(p-d.y[b]))))
        check(np.isnan(cv[o]).all() and np.isfinite(cv[t]).all(),"Calibration leakage")
        if k:
            cal=factors(d.y[t],cv[t])
            factors_out.append(dict(fold=k,**cal))
            mods,pr,info,terms=regress(d,t,o)
            details.append(dict(scope=k,inner=0,**info))
            pr[MED]=np.full(len(o),np.median(d.y[t]))
            pr[GLOB],pr[COND]=correct(pr["Linear_log_L2"],cal)
            for arm in LIN:
                np.testing.assert_allclose(mods[arm].predict(d.x.iloc[o]),pr[arm],rtol=1e-9)
                coefs.extend(dict(fold=k,model=arm,term=name,beta=val)
                             for name,val in zip(terms,mods[arm].beta))
            for name in ROWS:
                pred[name][o]=pr[name]
                metrics.append(dict(fold=k,model=name,**scores(d,pr[name],o)))
        print("Linear scope",k,"verified",flush=True)
    summary=[dict(model=name,**scores(d,pred[name])) for name in ROWS]
    check(len(inner_scores)==72 and len(metrics)==35,"Linear results incomplete")
    save(summary,"linear_scores")
    save(metrics,"linear_folds")
    save(inner_scores,"linear_inner")
    save(details,"linear_checks")
    save(factors_out,"linear_correction")
    save(coefs,"linear_terms",True)
    save(dict(source_row_id=d.x.index.to_numpy(),fold=d.fold,**pred),"linear_oof",True)
    files=[PUB/f"linear_{s}.csv" for s in ["scores","folds","inner","checks","correction"]]+[PR/"linear_oof.csv"]
    dump(PR/"linear_complete.json",dict(code=fingerprint(),artifacts={p.name:sha(p.read_bytes()) for p in files}))
    print(pd.DataFrame(summary)[["model","mae_rm","rmse_rm","r2","bias_rm"]].to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
