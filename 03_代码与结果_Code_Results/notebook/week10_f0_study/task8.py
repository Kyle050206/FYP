"""Development-only sensitivity analyses. No re-selection on outer outcomes.
All adjustments are evaluated as paired alternatives to an unchanged reference.
"""
from .common import *
from . import models as fit, task7 as t7
from sklearn.model_selection import GroupKFold

LOG_L2=[a for a in ARMS if a.endswith('_log_L2')]
JOINT=t7.JOINT['primary']
WEIGHT='survey_training'
GROUP='group_all_15'
CAL='cross_fit_log_L2'

def group_assignment(d):
    """The original split remains primary. All 15 recorded fields define a match."""
    folds=np.zeros(len(d.y),int)
    for k,(t,v) in enumerate(GroupKFold(n_splits=5).split(d.x,groups=d.exact),1):
        check(not np.intersect1d(d.exact[t],d.exact[v]).size,'Exact matches crossed the grouped boundary')
        check(not folds[v].any() and len(t)+len(v)==len(folds),'Grouped coverage')
        folds[v]=k
    check(set(folds)==set(OUTER),'Missing grouped fold')
    return folds

def repeats(d,groupfold):
    rows=[]
    for key,labels in [('all_15',d.exact),('nonpay_13',d.nonpay)]:
        g=pd.DataFrame(dict(code=labels,base=d.fold,grouped=groupfold,wage=d.y)).groupby('code')
        n=g.size()
        dup=n>1
        old=g.base.nunique()>1
        new=g.grouped.nunique()>1
        rows.append(dict(key=key,distinct=len(n),repeated_groups=dup.sum(),rows_in_groups=n[dup].sum(),
            excess=len(labels)-len(n),largest=n.max(),cross_groups=old.sum(),cross_rows=n[old].sum(),
            different_wages=(g.wage.nunique()>1).sum(),cross_groups_after=new.sum(),cross_rows_after=n[new].sum()))
    check(rows[0]['cross_rows_after']==0,'All-15 grouping failed')
    old=pd.read_csv(PUB/'duplicates.csv').set_index('key')
    for r in rows:
        check(all(old.loc[r['key'],name]==r[name] for name in old.columns),'Historical counts changed')
    return rows

def reference_jobs(rows):
    preferred=fit.choose(rows,0)[0]
    plan={}
    expected={}
    for k in OUTER:
        s=fit.choose(rows,k)
        plan[WEIGHT,k,JOINT]=(WEIGHT,k,s,0)
        plan[GROUP,k,JOINT]=(GROUP,k,s,0)
        plan[GROUP,k,preferred]=(GROUP,k,fit.choose(rows,k,arm=preferred),0)
        for arm in LOG_L2:
            chosen=next(r for r in rows if r['scope']==k and r['plan']=='primary' and r['arm']==arm)
            for j in (1,2,3):
                job=(CAL,k,fit.setting(chosen),j)
                expected[job]=chosen[f'inner{j}_rm']
    unique=sorted(set(plan.values())|set(expected))
    check(len(expected)==60 and len(plan)==15 and 70<=len(unique)<=75,'Incorrect sensitivity task list')
    return preferred,plan,expected,unique

def path_for(job):
    mode,k,s,j=job
    return local(8)/'runs'/mode/(fit.stem(k,s)+f'_i{j}')

def membership(d,groupfold,job):
    mode,k,s,j=job
    if mode==CAL:
        t,v=split(k,j)
        check(not (d.fold[np.r_[t,v]]==k).any(),'Outer validation used for correction')
    elif mode==GROUP:t,v=np.flatnonzero(groupfold!=k),np.flatnonzero(groupfold==k)
    else:
        check(mode==WEIGHT,'Unknown sensitivity')
        t,v=parts(d,k)
    return t,v

@lru_cache(maxsize=1)
def group_cache():
    return group_assignment(sample())

def run_job(job):
    mode,k,s,j=job
    d=sample()
    t,v=membership(d,group_cache(),job)
    dst=path_for(job)
    if mode!=CAL:
        return fit.bootstrap(dst,k,s,t,v,weighted=(mode==WEIGHT),role=mode)
    # Recover only the selected training-side cross-fitted predictions.
    # Discard calibration models immediately. No outer records are used here.
    npfile=dst/'crossfit.npz'
    record=dst/'record.json'
    identity=dict(setting=list(s),scope=k,inner=j,version=fit.version(),fit_hash=digest(d.x.index[t]),
                  score_hash=digest(d.x.index[v]))
    if not record.exists():
        _,_,p,gap=fit.fit_one(d,t,v,s)
        check(np.isfinite(p).all() and min(p)>0,'Invalid retransformation input')
        npz(npfile,pos=v,pred=p)
        put(record,dict(**identity,trim_gap_rm=gap,mae_rm=np.mean(abs(p-d.y[v])),sha256=hashfile(npfile)))
    doc=meta(record)
    check(all(doc[a]==b for a,b in identity.items()) and doc['sha256']==hashfile(npfile),'Wrong crossfit cache')
    return doc

def recover(d,k,s,expected):
    t,o=parts(d,k)
    p=np.full(len(d.y),np.nan)
    gaps=[]
    for j in (1,2,3):
        job=CAL,k,s,j
        _,v=split(k,j)
        with np.load(path_for(job)/'crossfit.npz',allow_pickle=False) as f:
            check(np.array_equal(f['pos'],v) and np.isnan(p[v]).all(),'Repeated or misordered correction row')
            p[v]=f['pred']
        gaps.append(float(abs(np.mean(abs(d.y[v]-p[v]))-expected[job])))
    check(np.isnan(p[o]).all() and np.isfinite(p[t]).all() and max(gaps)<TOL,'Selected inner scores differ')
    return linear.factors(d.y[t],p[t]),max(gaps)

def calibration(d,rows,base,expected):
    output={};audit=[]
    for a in LOG_L2:
        g=np.full(len(d.y),np.nan)
        c=g.copy()
        for k in OUTER:
            s=fit.choose(rows,k,arm=a)
            t,v=parts(d,k)
            factors,err=recover(d,k,s,expected)
            g[v],c[v]=linear.correct(base[a][v],factors)
            audit.append(dict(scope=k,arm=a,draw=s[1],rounds=s[2],training_rows=len(t),validation_rows=len(v),
                              max_replay_mae_gap_rm=err,**factors))
        check(np.isfinite([g,c]).all() and min(g)>0 and min(c)>0,'Correction incomplete')
        output[a+'_global']=g
        output[a+'_conditional']=c
    hist=pd.read_csv(PR/'linear_oof.csv',float_precision='round_trip')
    np.testing.assert_array_equal(hist.source_row_id,d.x.index)
    for suffix,q in [('global',linear.GLOB),('conditional',linear.COND)]:
        np.testing.assert_allclose(output['Linear_log_L2_'+suffix],hist[q].to_numpy(),atol=TOL,rtol=0)
    return output,audit

def reconstruct(d,groupfold,plan,preferred):
    estimates={};registry=[]
    for mode,ref in [(WEIGHT,JOINT),(GROUP,JOINT),(GROUP,preferred)]:
        yhat=np.full(len(d.y),np.nan)
        for k in OUTER:
            job=plan[mode,k,ref]
            _,_,s,_=job
            t,v=membership(d,groupfold,job)
            check(np.isnan(yhat[v]).all(),'Overlap')
            yhat[v]=fit.heldout(path_for(job),s,v)
            registry.append(dict(experiment=mode,reference=ref,fold=k,arm=s[0],draw=s[1],rounds=s[2],
                     training_rows=len(t),validation_rows=len(v),original_validation_overlap=int(sum(d.fold[v]==k)),
                     weight_normalizer=d.w[t].mean() if mode==WEIGHT else 1.,
                     weight_mean=(d.w[t]/d.w[t].mean()).mean() if mode==WEIGHT else 1.))
        check(np.isfinite(yhat).all(),'Missing sensitivity prediction')
        estimates[mode+'__'+ref]=yhat
    return estimates,registry

def weight_breakdown(d,forecast,label):
    """Decompose survey minus equal MAE, changing state shares first."""
    ae=abs(forecast-d.y)
    states=d.x.State.to_numpy()
    totals=[]
    for st in sorted(set(states)):
        mask=states==st
        p=mask.mean()
        q=d.w[mask].sum()/d.w.sum()
        e=ae[mask].mean()
        w=np.average(ae[mask],weights=d.w[mask])
        totals.append(dict(training=label,state_code=int(st),n=int(mask.sum()),sample_share=p,survey_share=q,
                           equal_mae_rm=e,survey_mae_rm=w,state_mix_rm=(q-p)*e,within_state_rm=q*(w-e)))
    change=np.average(ae,weights=d.w)-ae.mean()
    between=sum(q['state_mix_rm'] for q in totals)
    within=sum(q['within_state_rm'] for q in totals)
    check(abs(within+between-change)<TOL,'Survey reconciliation')
    return totals,dict(training=label,state_mix_rm=between,within_state_rm=within,total_rm=change)

def evaluate(d,base,alt,groupfold,preferred):
    effects=[];profile=[]
    def compare(name,ref,kind,p,assignment):
        for k in [0,*OUTER]:
            i=np.arange(len(d.y)) if k==0 else np.flatnonzero(assignment==k)
            current=scores(d,p[i],i)
            control=scores(d,base[ref][i],i)
            delta={'delta_'+m:current[m]-control[m] for m in ('mae_rm','rmse_rm','weighted_mae_rm','bias_rm','weighted_bias_rm','d10_mae_rm')}
            effects.append(dict(analysis=name,reference=ref,variant=kind,fold=k,
                partition='all_15_grouped' if name==GROUP else 'original',**current,**delta))
    for a in LOG_L2:
        compare(CAL,a,'direct',base[a],d.fold)
        for variant in ('global','conditional'):
            compare(CAL,a,variant,alt[a+'_'+variant],d.fold)
        compare(CAL,a,'log_L1_direct',base[a[:-2]+'L1'],d.fold)
    compare(WEIGHT,JOINT,'equal_training',base[JOINT],d.fold)
    compare(WEIGHT,JOINT,'survey_training',alt[WEIGHT+'__'+JOINT],d.fold)
    labels,inverse,count=np.unique(d.exact,return_inverse=True,return_counts=True)
    cross=pd.DataFrame(dict(g=d.exact,f=d.fold)).groupby('g').f.transform('nunique').to_numpy()>1
    for ref in (JOINT,preferred):
        q=alt[GROUP+'__'+ref]
        compare(GROUP,ref,'original_oof_on_same_rows',base[ref],groupfold)
        compare(GROUP,ref,'grouped_refit',q,groupfold)
        for level,mask in [('singleton',count[inverse]==1),('all_repeated',count[inverse]>1),('original_cross_fold',cross)]:
            e0=abs(base[ref][mask]-d.y[mask])
            e1=abs(q[mask]-d.y[mask])
            profile.append(dict(reference=ref,subset=level,n=len(e0),original_mae_rm=e0.mean(),grouped_mae_rm=e1.mean(),
                                delta_rm=(e1-e0).mean()))
    df=pd.DataFrame(effects)
    check(len(df)==132 and len(df[df.fold.eq(0)])==22 and np.isfinite(df.select_dtypes('number')).all().all(),'Metrics incomplete')
    return df,profile

def run(workers):
    parent=verified(7)
    check(parent['model_code']==fit.version() and parent['code']==hashfile(Path(t7.__file__)),'Unverified parent')
    d=sample();rows=t7.choices();base=t7.aligned(d)
    gf=group_cache()
    preferred,plan,expected,jobs=reference_jobs(rows)
    guard()
    table(8,'group_coverage',repeats(d,gf))
    count=0
    def track(job,record):
        nonlocal count
        if job in expected:
            check(abs(record['mae_rm']-expected[job])<TOL,'Inner score drift')
        else:
            check(record['weighted']==(job[0]==WEIGHT) and abs(record['normalised_training_weight']-1)<1e-12,
                  'Training weights changed')
        count+=1
        state(8,'paired_refits',done=count,total=len(jobs))
    state(8,'paired_refits',done=0,total=len(jobs))
    pool_map(run_job,jobs,workers,track)
    check(count==len(jobs),'Incomplete jobs')
    guard()
    corrected,factors=calibration(d,rows,base,expected)
    comparison,registry=reconstruct(d,gf,plan,preferred)
    alt={**corrected,**comparison}
    table(8,'oof',dict(source_row_id=d.x.index.to_numpy(),fold=d.fold,groupfold=gf,**alt),private=True)
    saved=get(8,'oof',private=True)
    np.testing.assert_array_equal(saved.source_row_id,d.x.index)
    for a,z in alt.items():np.testing.assert_array_equal(saved[a],z)
    df,profile=evaluate(d,base,alt,gf,preferred)
    table(8,'pooled_sensitivity',df[df.fold.eq(0)])
    table(8,'fold_sensitivity',df[df.fold.ne(0)])
    table(8,'calibration_factors',factors)
    table(8,'model_registry',registry)
    table(8,'duplicate_slices',profile)
    state_rows=[];parts_weight=[]
    for label,p in [('equal',base[JOINT]),('survey',comparison[WEIGHT+'__'+JOINT])]:
        details,overall=weight_breakdown(d,p,label)
        state_rows.extend(details)
        parts_weight.append(overall)
    table(8,'state_weight_detail',state_rows)
    table(8,'weight_decomposition',parts_weight)
    artifacts=[local(8)/'oof.csv']
    for job in jobs:
        path=path_for(job)
        if job[0]==CAL:artifacts.extend([path/'record.json',path/'crossfit.npz'])
        else:artifacts.extend(fit.archive_paths(path))
    check(len(factors)==20 and len(registry)==15 and len(alt)==11 and len(profile)==6,'Task 8 coverage')
    guard()
    seal(8,dict(parent=hashfile(out(7)/'PASS.json'),models_and_calibration_fits=count,
                weight_scope='Fixed joint inner choices, training weights normalised within each training fold',
                duplicate_scope='Retrospective grouping on all 15 fields at fixed settings by fold number. The split changes too.',
                log_L2_calibration_arms=LOG_L2,maximum_replay_mae_gap_rm=max(x['max_replay_mae_gap_rm'] for x in factors),
                development_arm=preferred,code=hashfile(Path(__file__)),rows=len(d.y)),artifacts)
