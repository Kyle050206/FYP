"""Shared, development-only contracts for the approved nine-input study."""
from __future__ import annotations
import os, json, shutil, sys, time, hashlib, tempfile
from datetime import datetime
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
import pandas as pd
from week10_f0 import data as f0, linear
from week10_f0.data import P, S, XCOL, NOM, LIN, BOOST, EDU, ROOT, PR, PUB, parts, inner, check, digest, sha, write, dump, scores
from week10_f0_pilot import core as pilot
from week10_f0_pilot.controller import power

SRC=Path(__file__).resolve().parent
PRIVATE=PR/'study_v1'
PUBLIC=PUB/'study_v1'
GRID=tuple(pilot.GRID)
FAMILIES=pilot.FAMILIES
ARMS=tuple(LIN+BOOST)
PLAN=dict(primary=(48,4800),draw24=(24,4800),cap1200=(48,1200),cap2400=(48,2400))
OUTER=(1,2,3,4,5)
SCOPES=(*OUTER,0)
TOL=1e-8
def read(p):
    return Path(p).read_text(encoding="utf8")
def meta(p):
    return json.loads(read(p))
def hashfile(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def jsonable(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,Path):return str(v)
    raise TypeError(str(type(v)))
def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,default=jsonable,separators=(',',':'))
def signature(x):
    return sha(canonical(x).encode())
def put(path,x):
    write(path,canonical(x)+'\n')
def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')
def out(n):
    return PUBLIC/f'task{n}'
def local(n):
    return PRIVATE/f'task{n}'
def table(n,stem,records,private=False):
    frame=pd.DataFrame(records)
    if not private:
        check(not set(frame.columns)&{'source_row_id','forecast','actual','prediction_rm','actual_rm','weight','case_pos','control_pos','index','pos'},"Private fields in public table")
    dst=(local(n) if private else out(n))/(stem+'.csv')
    write(dst,frame.to_csv(index=False))
    return frame
def get(n,stem,private=False):
    return pd.read_csv((local(n) if private else out(n))/(stem+'.csv'),float_precision='round_trip')
def npz(path,**data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f'.{os.getpid()}.part.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(path)
def study_contract():
    expected=["State","Strata","Sex","Age","Ethnic_Group","Marital_Status","Educational_Attainment","Occupation_Group","Industry_Section"]
    check(XCOL==expected==P['scope']['raw_predictor_allowlist'] and len(NOM)==7,'Unexpected raw fields')
    check(P['holdout_access'] is False and P['status']=='DEVELOPMENT_ONLY' and P['scope']['target']==f0.TARGET,'Development only')
    check(len(ARMS)==16 and tuple(BOOST)==pilot.ARMS and GRID==(25,50,75,*range(100,4801,100)),'Wrong design')
    check(P['search']['primary_budget']==[48,4800] and P['search']['one_factor_sensitivities']==[list(v) for v in list(PLAN.values())[1:]],'Search changed')
    for f in FAMILIES:
        draws=P['candidates'][f]
        check([q['draw'] for q in draws]==list(range(1,49)) and len(set(signature(q['params']) for q in draws))==48,'Draws changed')
    check((PR/'development_only.csv').is_file(),'Preverified development extract missing. Do not access mixed files.')
    vs=meta(PR/'linear_complete.json')
    check(vs['code']==linear.fingerprint(),'Linear run mismatch')
    for name,expected_hash in vs['artifacts'].items():
        check(hashfile((PR if name=='linear_oof.csv' else PUB)/name)==expected_hash,"Linear result changed")
    return dict(pilot=pilot.STAMP,linear=signature(vs),search=signature(P['candidates']),
                source=hashfile(f0.CFG),features=XCOL,target=f0.TARGET,threads_per_fit=1,
                implementation=4,catboost_max_ctr_complexity=4,holdout_access=False)
def verify_pilot():
    p=pilot.REPORT
    a=meta(p/'approval_all.json')
    chk=meta(p/'review_manifest.json')
    check(a['fit_signature']==pilot.STAMP and a['mode']=='all' and not a['holdout_scored'] and not a['outer_scored'],'Pilot provenance')
    check(a['main_curves']==72 and a['cold_fits']==a['checkpoints']==3672 and a['min_checkpoints_per_arm']==51,'Pilot coverage')
    check(a['all_72_reloaded'] and a['skipped']==2 and a['models_unchanged'] and a['duplicate_summary']==a['duplicate_stages']==0,'Pilot restart')
    for lab in ['cold_gap_rm','cold_mae_gap_rm','max_staged_gap_rm','max_staged_mae_gap_rm']:
        check(0<=a[lab]<TOL,'Pilot discrepancy')
    for key,h in chk['source_evidence'].items():
        file=(ROOT/key).resolve()
        check(file.is_relative_to(ROOT) and 'private' not in file.parts and file.suffix in ['.json','.txt','.csv','.py'] and hashfile(file)==h,'Source evidence differs')
    def frame(name):
        return pd.read_csv(p/(name+'.csv'),float_precision='round_trip')
    scores1=frame('staged_scores')
    allpts=frame('direct_all')
    replay=frame('replay')
    needed={(key,k) for key in pilot.KEYS for k in GRID}
    for t in (scores1,allpts,replay):
        check(len(t)==3672 and set(zip(t.key,t.rounds))==needed,'Missing key')
        check(t.mae_gap_rm.ge(0).all() and t.mae_gap_rm.lt(TOL).all(),'Pilot MAE gap')
    joint=scores1.merge(allpts,on=['key','rounds'],validate='one_to_one')
    check((joint.mae_rm-joint.direct_mae_rm).abs().max()<TOL and allpts.max_prediction_gap_rm.lt(TOL).all(),'Cold validation')
    check(frame('encoder_restore').encoder_restored.all() and frame('curves').reload_identical.all(),'Pilot reload')
    return a
@lru_cache(maxsize=1)
def sample():
    cache=PR/'development_only.csv'
    check(cache.is_file() and hashfile(cache)==S['development_text_sha256'],'Development snapshot required')
    d=f0.load(audit=False)
    check(len(d.y)==21940 and digest(d.x.index)==S['dev_id_order_sha256'],'Row ids changed')
    for k in SCOPES:
        t,v=parts(d,k)
        if k:
            check(digest(d.x.index[t])==S['outer_manifest'][str(k)]['train_sha256'] and digest(d.x.index[v])==S['outer_manifest'][str(k)]['validation_sha256'],'Outer split')
        seen=np.zeros(len(d.y),int)
        for j,a,b in inner(d,k):
            m=next(m for m in S['inner_splits'] if m['scope']==k and m['inner']==j)
            check(all(digest(d.x.index[pos])==m[lab+'_hash'] for pos,lab in [(a,'train'),(b,'validation'),(v,'outer')]),'Inner split')
            check(len(a)+len(b)==len(t) and np.array_equal(np.sort(np.r_[a,b]),t),'Split overlap')
            seen[b]+=1
        check((seen[t]==1).all() and (seen[v]==0).all(),'Cross-fold contamination')
    return d

@lru_cache(maxsize=4)
def split(k,j):
    d=sample()
    return next((a,b) for jj,a,b in inner(d,k) if jj==j)

def verify_design():
    d=sample()
    info=[]
    for k in SCOPES:
        for j in [1,2,3]:
            t,v=split(k,j)
            tr,va=d.x.iloc[t],d.x.iloc[v]
            for fam in ['CatBoost','XGBoost','LightGBM']:
                _,x,m=pilot.features(tr,va,fam)
                check(m['train_id_hash']==digest(tr.index) and m['valid_id_hash']==digest(va.index),'Fold encoding')
                info.append(dict(scope=k,inner=j,family=fam,**m))
    df=pd.DataFrame(info)
    check(len(df)==54 and df[df.family!='CatBoost'].groupby(['scope','inner']).schema_sha256.nunique().eq(1).all(),'One-hot contracts')
    # Force an unseen validation-only state without modifying any survey row.
    t,v=split(1,1)
    tr=d.x.iloc[t]
    va=d.x.iloc[v].copy()
    va.iloc[0,va.columns.get_loc("State")]=999
    for fam in ('XGBoost','LightGBM'):
        before,_,m=pilot.features(tr,d.x.iloc[v],fam)
        after,test,q=pilot.features(tr,va,fam)
        check(m['schema_sha256']==q['schema_sha256'] and np.array_equal(before,after) and not test[0,:tr.State.nunique()].any() and q['unseen_nominal_cells']==m['unseen_nominal_cells']+1,'Validation-only category influenced fit')
    return df

class Paused(Exception):pass
def guard():
    if (PRIVATE/'PAUSE').exists() or (pilot.OUT/'PAUSE').exists():raise Paused('Pause marker')
    if not power():raise Paused('AC disconnected')
    if shutil.disk_usage(ROOT).free<4*2**30:raise Paused('Less than 4 GiB free')
def state(n,phase,**kw):
    put(PRIVATE/f'task{n}_state.json',dict(phase=phase,pid=os.getpid(),updated=timestamp(),**kw))
def pool_map(fn,tasks,workers,on_done=None):
    tasks=iter(tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active={}
        stop=None
        while True:
            if not stop:
                try:guard()
                except Paused as reason:stop=reason
            while not stop and len(active)<workers:
                item=next(tasks,None)
                if item is None:break
                active[pool.submit(fn,item)]=item
            if not active:break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for obj in done:
                task=active.pop(obj)
                result=obj.result()
                if on_done:on_done(task,result)
        if stop: raise stop

def seal(n,values,extra=()):
    folder=out(n)
    files=sorted([*folder.glob('*.csv'),*folder.glob('*.png'),*[p for p in folder.glob('*.json') if p.name!='PASS.json']])
    check(files and not values.get('test_scored',False),'Nothing to certify')
    put(local(n)/'files.json',{str(p.relative_to(ROOT)):hashfile(p) for p in extra})
    put(folder/'PASS.json',dict(stage=n,finished=timestamp(),test_scored=False,signature=signature(study_contract()),
        files={p.name:hashfile(p) for p in files},private_manifest=hashfile(local(n)/'files.json'),**values))
    state(n,'passed')
    print('TASK',n,'PASS',values,flush=True)
def verified(n):
    report=meta(out(n)/'PASS.json')
    check(report['stage']==n and not report['test_scored'] and report['signature']==signature(study_contract()),'Wrong study')
    check(all(hashfile(out(n)/p)==h for p,h in report['files'].items()),'Report changed')
    check(hashfile(local(n)/'files.json')==report['private_manifest'],'Private manifest changed')
    for p,h in meta(local(n)/'files.json').items():
        check(hashfile(ROOT/p)==h,'Dependent artifact changed')
    return report
