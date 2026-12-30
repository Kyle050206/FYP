"""Validate the pilot as a whole. The comparison never ranks the arms or tunes parameters."""
import argparse, json, os, sys, math, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from .core import (STAMP, OUT,REPORT,SRC,CFG,HERE, KEYS, FAMILIES, ARMS, GRID, TOL, P, PR,
                   pathhash,checkpoint,modelpath,check,write,dump,digest)
from .controller import validate
from .direct import consolidate,schedule,CODE

def csv(df,name):
    write(REPORT/f"{name}.csv",df.to_csv(index=False))

def read(path):
    return json.loads(path.read_text())

def review_resume(curves,stages):
    ids={p.stem for p in (OUT/'jobs').glob('*.json')}
    check(ids==set(KEYS)==set(curves.key) and len(curves)==72 and curves.key.is_unique,"72 curves")
    check(len(stages)==3672 and not stages.duplicated(['key','rounds']).any(),"Repeated score")
    for key,z in stages.groupby('key'):
        job=validate(key)
        check(z.rounds.tolist()==list(GRID),"Wrong checkpoints")
        np.testing.assert_allclose(job['mae'],z.mae_rm,atol=1e-9,rtol=0)
    stop=read(OUT/"interrupt.json")
    restart=read(OUT/"resume.json")
    check(stop['pid']!=restart['pid'] and stop['status']=='deliberate_SIGINT' and restart['status']=='complete',"Missing restart")
    check(len(restart["skipped"])==2 and set(stop['unmodified_files'])==set(restart['skipped']),"Unexpected skips")
    evidence=[]
    for k,v in stop["unmodified_files"].items():
        current=[pathhash(checkpoint(k)),checkpoint(k).stat().st_mtime_ns,pathhash(modelpath(k)),modelpath(k).stat().st_mtime_ns]
        check(v==current,"Reprocessed completed item")
        evidence.append(dict(key=k,skipped_at_resume=True,score_hash_unchanged=True,
                        score_mtime_unchanged=True,model_hash_unchanged=True,model_mtime_unchanged=True))
    csv(pd.DataFrame(evidence),"resume_evidence")
    check(restart['initial_files_unchanged'] and restart["finished"]==72,"Bad state")
    return restart,stop

def perf(curves):
    df=curves.copy()
    df['model_mib']=df.model_bytes/2**20
    df['metric_kib']=df.checkpoint_bytes/1024
    df['allocated_kib']=[checkpoint(k).stat().st_blocks*.5 for k in df.key]
    df['allocated_model_mib']=[modelpath(k).stat().st_blocks/2048 for k in df.key]
    df['model_disk_check']=[modelpath(k).stat().st_size for k in df.key]
    check(df.model_disk_check.eq(df.model_bytes).all(),'Model sizes changed')
    df['active_s']=df.fit_s+df.prep_s+df.score_s
    np.testing.assert_allclose(df.active_s,df.curve_s)
    per=['arm']
    def tab(group):
        result=df.groupby(group,sort=False).agg(n=('key','size'),mean_s=('active_s','mean'),min_s=('active_s','min'),
            max_s=('active_s','max'),fit_mean_s=('fit_s','mean'),encoding_mean_s=('prep_s','mean'),
            staged_scoring_mean_s=('score_s','mean'),verification_mean_s=('check_s','mean'),
            peak_rss_mib=('peak_mib','max'),audit_peak_rss_mib=('pilot_peak_mib','max'),
            mean_model_mib=('model_mib','mean'),mean_json_kib=('metric_kib','mean'),
            mean_allocated_json_kib=('allocated_kib','mean'),mean_allocated_model_mib=('allocated_model_mib','mean')).reset_index()
        return result
    arms=tab(['arm'])
    draws=tab(['arm','draw'])
    check(len(arms)==12 and arms.n.eq(6).all() and draws.n.eq(3).all(),"Incomplete performance table")
    arms["family"]=arms.arm.str.split("_").str[0]
    arms['forecast_curves']=864
    arms['six_worker_hours']=arms.mean_s*864/(6*3600)
    csv(arms,"performance")
    csv(draws,"performance_by_draw")
    # Average of equally sized arm samples. Full-development inner folds are 25% larger.
    total=10368; worker_hours=arms.mean_s.sum()*864/3600
    projection=[]
    for w in (1,4,6):
        projection.append(dict(workers=w,curves=total,observed_mix_worker_h=worker_hours,
             wall_h_equal_throughput=worker_hours/w,
             wall_h_adjusted_full_dev=worker_hours*(5+1.25)/6/w,
             wall_h_adjusted_80pct_efficiency=worker_hours*(5+1.25)/6/(.8*w),
             all_draw1_h=draws.query('draw==1').mean_s.mean()*total/3600/w,
             all_draw2_h=draws.query('draw==2').mean_s.mean()*total/3600/w))
    csv(pd.DataFrame(projection),"forecast")
    # Logical record bytes and filesystem allocations differ for small files.
    disk=dict(n_curves=total,planned_checkpoints=total*len(GRID),
          pilot_model_mib=df.model_mib.sum(),pilot_metric_json_mib=df.metric_kib.sum()/1024,
          pilot_allocated_model_mib=df.allocated_model_mib.sum(),
          pilot_allocated_json_mib=df.allocated_kib.sum()/1024,
          public_scores_mib=(REPORT/'staged_scores.csv').stat().st_size/2**20,
          full_metric_json_mib=df.metric_kib.mean()*total/1024,
          full_allocated_json_mib=df.allocated_kib.mean()*total/1024,
          full_score_csv_mib=(REPORT/'staged_scores.csv').stat().st_size*144/2**20,
          full_if_all_models_gib=df.model_mib.mean()*total/1024,
          free_gib_at_review=os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize/2**30,
          largest_model_mib=df.model_mib.max(),largest_worker_mib=df.peak_mib.max())
    dump(REPORT/'storage.json',disk)
    return arms,projection,disk

def review(mode):
    curves=pd.read_csv(REPORT/'curves.csv',float_precision='round_trip')
    stages=pd.read_csv(REPORT/'staged_scores.csv',float_precision='round_trip')
    restart,stop=review_resume(curves,stages)
    check(curves.signature.eq(STAMP).all() and curves.outer.eq(1).all(),"Unexpected source")
    check(curves.n_nominal.eq(7).all() and curves.n_inputs.eq(9).all() and curves.ordered_education.eq("1 2 3 4").all(),"Unexpected inputs")
    check(curves.column_order_equal.all() and curves.reload_identical.all(),"Feature order or reload")
    check(curves.unseen_nominal_cells.eq(0).all(),"Unexpected categories")
    check(max(stages.max_prediction_gap_rm.max(),stages.mae_gap_rm.max())<TOL,"Prefix consistency")
    cols=['family','inner','n_train','n_valid','encoding','width','ordered_education','column_order_equal',
             'unseen_nominal_cells','schema_sha256','train_id_hash','valid_id_hash']
    enc=curves.assign(family=curves.arm.str.split('_').str[0])[cols].drop_duplicates().sort_values(['family','inner'])
    check(len(enc)==9 and enc.groupby('inner').train_id_hash.nunique().eq(1).all(),"Fold encoders")
    check(enc.query("family=='CatBoost'").width.eq(9).all(),"Native columns")
    d=enc.query("family!='CatBoost'")
    check(d.width.eq(59).all() and d.groupby('inner').schema_sha256.nunique().eq(1).all(),"One-hot mismatch")
    csv(enc,"feature_audit")
    arms,projection,disk=perf(curves)
    stats=dict(main_curves=72,checkpoints=3672,fit_signature=STAMP,all_72_reloaded=True,
          max_staged_gap_rm=float(stages.max_prediction_gap_rm.max()),max_staged_mae_gap_rm=float(stages.mae_gap_rm.max()),
          saved_before_stop=2,skipped=2,models_unchanged=True,duplicate_summary=0,duplicate_stages=0,
          elapsed_before_stop=stop['elapsed_s'],elapsed_after_resume=restart['elapsed_s'],mode=mode,
          main_training_worker_seconds=float(curves.curve_s.sum()),one_shot_and_reload_worker_seconds=float(curves.check_s.sum()),
          holdout_scored=False,outer_scored=False,full_search_started=False)
    if mode!='main':
        x=consolidate(mode)
        needed={(key,k) for key in KEYS for k in schedule(mode,key)}
        check(len(x)==len(needed) and set(zip(x.key,x.rounds))==needed,"Cold coverage incomplete")
        joined=x.merge(stages,on=['key','rounds'],validate='one_to_one',suffixes=['_cold','_prefix'])
        check((joined.direct_mae_rm-joined.mae_rm).abs().max()<TOL,'MAE mismatch')
        check(max(x.max_prediction_gap_rm.max(),x.mae_gap_rm.max())<TOL,"Direct fit tolerance")
        cold=x.groupby('arm').agg(fits=('key','size'),unique_rounds=('rounds','nunique'),
            max_rm=('max_prediction_gap_rm','max'),max_mae_rm=('mae_gap_rm','max'),
            seconds=('seconds','sum')).reset_index()
        csv(cold,'direct_audit')
        stats.update(cold_fits=len(x),cold_gap_rm=float(x.max_prediction_gap_rm.max()),
            cold_mae_gap_rm=float(x.mae_gap_rm.max()),cold_fit_worker_s=float(x.seconds.sum()),
            validation_values=int(x.n_validation.sum()),min_checkpoints_per_arm=int(cold.unique_rounds.min()))
    dump(REPORT/('approval_'+mode+'.json'),stats)
    print(arms[['arm','n','mean_s','peak_rss_mib','mean_model_mib','mean_json_kib']].round(3).to_string(index=False))
    print(stats,projection[-1],disk)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=['main','all','rotate','sample'],required=True)
    review(p.parse_args().mode)
