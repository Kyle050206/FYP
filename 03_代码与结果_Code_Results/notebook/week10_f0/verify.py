"""Recompute every reported row from the saved development predictions, without model fitting."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from .data import (ROOT, PR, PUB, HERE, LIN, load, parts, save, sha, dump, check)
from .linear import Design, fingerprint, ROWS, MED, GLOB, COND

def verify_scores(y,p,w,q,expected):
    top=q==10
    b=p-y
    ref=[len(y),mean_absolute_error(y,p),root_mean_squared_error(y,p),r2_score(y,p),
         b.mean(),mean_absolute_error(y,p,sample_weight=w),b.dot(w)/w.sum(),
         top.sum(),mean_absolute_error(y[top],p[top]),b[top].mean(),
         100*(p[top]<=y[top]*.7).mean(),(p<0).sum(),mean_absolute_error(y,p.clip(min=0))]
    names=["rows","mae_rm","rmse_rm","r2","bias_rm","weighted_mae_rm","weighted_bias_rm","d10_rows",
           "d10_mae_rm","d10_bias_rm","d10_severe_pct","negative_count","zero_floor_mae_rm"]
    np.testing.assert_allclose(expected[names].astype(float),ref,atol=1e-8,rtol=1e-11)

def replay_lad(d,new):
    # Recover coefficient representations from previously stored *predictions*,
    # never using observed validation salaries for fitting or parameter choice.
    path=ROOT/"results/week10/development_review/v1/private/matched_log_absolute_oof.csv"
    archive=pd.read_csv(path,usecols=["source_row_id","linear_F0"],index_col="source_row_id")
    check(archive.index.is_unique and set(archive.index)==set(d.x.index),"Old F0 IDs")
    old=archive.loc[d.x.index,"linear_F0"].to_numpy()
    vals=[]
    for k in range(1,6):
        t,v=parts(d,k)
        enc=Design.fit(d.x.iloc[t]); a=enc.apply(d.x.iloc[t])[0]; b=enc.apply(d.x.iloc[v])[0]
        observed=np.c_[old[v],new[v]]
        beta,_,rank,_=np.linalg.lstsq(b,np.log(observed),rcond=None)
        check(rank==b.shape[1],"Cannot uniquely recover archived coefficients")
        error=np.max(abs(np.exp(b@beta)-observed))
        obj=np.mean(abs(a@beta-np.log(d.y[t])[:,None]),axis=0)
        check(error<1e-6 and abs(obj[0]-obj[1])<1e-9,"Archived prediction check")
        vals.append(dict(fold=k,old_train_log_lad=obj[0],new_train_log_lad=obj[1],
            abs_objective_gap=abs(obj[0]-obj[1]),reconstruction_max_rm=error,
            old_mae_rm=np.mean(abs(old[v]-d.y[v])),new_mae_rm=np.mean(abs(new[v]-d.y[v])),
            mean_prediction_change_rm=np.mean(abs(old[v]-new[v])),
            largest_prediction_change_rm=np.max(abs(old[v]-new[v]))))
    save(vals,"historical_linear_check")
    print("Archived and current MAE, average and maximum prediction changes",
          np.mean(abs(old-d.y)),np.mean(abs(new-d.y)),np.mean(abs(old-new)),np.max(abs(old-new)))
    print("Largest training loss discrepancy",max(row["abs_objective_gap"] for row in vals))

def validate(history=False):
    d=load()
    stamp=json.loads((PR/"linear_complete.json").read_text())
    check(stamp["code"]==fingerprint(),"Linear sources changed")
    for f,s in stamp["artifacts"].items():
        check(sha((PR/f if f.endswith("_oof.csv") else PUB/f).read_bytes())==s,"Result changed")
    check(sha((ROOT/"notebook/week10_f0/protocol_config.json").read_bytes())==stamp["code"]["protocol_config.json"],"Specification changed")
    for name,models,summary,folds in [("linear",ROWS,"linear_scores","linear_folds"),
          ("appendix",["GB_raw","GB_log","AdaBoost_raw","AdaBoost_log"],"week5_appendix","week5_appendix_folds")]:
        frame=pd.read_csv(PR/(name+"_oof.csv"),float_precision="round_trip")
        ptab=pd.read_csv(PUB/(summary+".csv")).set_index("model")
        ftab=pd.read_csv(PUB/(folds+".csv")).set_index(["model","fold"])
        check(len(ptab)==len(models) and len(ftab)==len(models)*5,"Result dimensions")
        check(frame.source_row_id.is_unique and np.isfinite(frame.to_numpy()).all(),"Incomplete fold predictions")
        np.testing.assert_array_equal(frame.source_row_id,d.x.index)
        np.testing.assert_array_equal(frame.fold,d.fold)
        for arm in models:
            predictions=frame[arm].to_numpy()
            verify_scores(d.y,predictions,d.w,d.dec,ptab.loc[arm])
            for k in range(1,6):
                t,v=parts(d,k)
                verify_scores(d.y[v],predictions[v],d.w[v],d.dec[v],ftab.loc[(arm,k)])
                if arm==MED:
                    np.testing.assert_allclose(predictions[v],np.median(d.y[t]))
        if name=="linear":
            out=[]
            cal=pd.read_csv(PUB/"linear_correction.csv").set_index("fold")
            for k in range(1,6):
                t,v=parts(d,k); row=cal.loc[k]; p=frame.Linear_log_L2.to_numpy()[v]
                np.testing.assert_allclose(frame[GLOB].to_numpy()[v],p*row.global_factor)
                bins=np.digitize(np.log(p),json.loads(row.cuts))
                np.testing.assert_allclose(frame[COND].to_numpy()[v],p*np.array(json.loads(row.factors))[bins])
            for k in [1,2,3,4,5,0]:
                lookup=(ftab.xs(k,level="fold") if k else ptab).mae_rm
                sq=lookup.Linear_raw_L2-lookup.Linear_log_L2
                ab=lookup.Linear_raw_L1-lookup.Linear_log_L1
                out.append(dict(fold=k,squared_saving_rm=sq,absolute_saving_rm=ab,
                     difference_rm=sq-ab,log_ols_minus_log_median_rm=lookup.Linear_log_L2-lookup.Linear_log_L1))
            save(out,"linear_contrasts")
            if history:
                replay_lad(d,frame.Linear_log_L1.to_numpy())
        print(name,len(models)*6,"metric rows verified")
    diagnostic=pd.read_csv(PUB/"linear_checks.csv")
    check(len(diagnostic)==23 and diagnostic["rank"].eq(diagnostic["columns"]).all(),"Rank checks")
    check(len(pd.read_csv(PUB/"linear_inner.csv"))==72,"Inner coverage")
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--compare-archived-f0",action="store_true")
    validate(p.parse_args().compare_archived_f0)
