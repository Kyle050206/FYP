"""Task 7. Score frozen inner decisions, with one prediction per held-out row.
The all-development refit is archived separately and has no validation score.
"""
from .common import *
from . import models as fit
from .search import contrast, run_id

JOINT={p:'joint_'+p for p in PLAN}
NAMES=[linear.MED,*ARMS,*JOINT.values()]

def choices():
    design=meta(out(7)/'design.json')
    check(design['run']==run_id() and design['slots']==528768,'Search design')
    rows=[]
    for k in SCOPES:
        file=local(7)/f'choices_s{k}.json'
        check(hashfile(file)==design['frozen'][str(k)],'Choice file changed')
        block=meta(file)
        check(block['study']==run_id() and block['scope']==k and len(block['rows'])==64,'Choice provenance')
        rows.extend(block['rows'])
    check(canonical(rows)==canonical(get(7,'inner_choices').to_dict('records')),'Summary differs from sealed choices')
    check(canonical(rows[:320])==canonical(get(7,'outer_choices_locked').to_dict('records')),'Outer choices changed')
    return rows

def verify_selection(k,rows):
    """Independently recover the winner and the tie break from the wide score export."""
    frame=get(7,f'inner_curves_s{k}')
    check(len(frame)==1728 and frame.scope.eq(k).all() and frame.checksum.nunique()==1728,'Incomplete inner table')
    check(frame.from_pilot.sum()==(72 if k==1 else 0),'Pilot count')
    frame=frame.set_index(['arm','draw','inner'],verify_integrity=True)
    ref=pd.read_csv(PUB/'linear_inner.csv',float_precision='round_trip')
    fixed=ref[ref.scope.eq(k)].pivot(index='inner',columns='arm',values='mae_rm')
    for a in ARMS:
        if a in BOOST:
            keys=pd.MultiIndex.from_product([[a],range(1,49),range(1,4)])
            arr=frame.reindex(keys)[[f'mae_{r}' for r in GRID]].to_numpy().reshape(48,3,51)
            check(np.isfinite(arr).all() and arr.min()>=0,'Missing or invalid score')
            avg=(arr[:,0,:]+arr[:,1,:]+arr[:,2,:])/3
        for name,(cap,limit) in PLAN.items():
            same=[r for r in rows if r['scope']==k and r['arm']==a and r['plan']==name]
            check(len(same)==1,'Repeated choice')
            row=same[0]
            if a in BOOST:
                best=min((avg[c,h],r,c+1) for c in range(cap) for h,r in enumerate(GRID) if r<=limit)
                value,rounds,draw=best
                z=arr[draw-1,:,GRID.index(rounds)]
            else:
                z=fixed[a].to_numpy()
                value,rounds,draw=np.mean(z),0,0
            check((row['inner_mae_rm'],row['rounds'],row['draw'])==(value,rounds,draw),'Choice not the minimum')
            np.testing.assert_array_equal([row[f'inner{i}_rm'] for i in (1,2,3)],z)
            check(row['params']==canonical(pilot.get_params(a,draw) if draw else {}),'Parameters changed')
    for name in PLAN:
        matches=[r for r in rows if r['scope']==k and r['plan']==name]
        best=min(matches,key=lambda r:(r['inner_mae_rm'],ARMS.index(r['arm']),r['rounds'],r['draw']))
        check(fit.choose(rows,k,name)==fit.setting(best),'Joint selection')
    return frame.checksum.tolist()

def refits(rows):
    selected=fit.choose(rows,0)
    jobs=set()
    for k in OUTER:
        jobs.update((k,fit.choose(rows,k,arm=a)) for a in BOOST)
        jobs.update((k,fit.choose(rows,k,plan)) for plan in PLAN)
        jobs.add((k,fit.choose(rows,k,arm=selected[0])))
    return sorted(jobs),selected

def archived_linear(d):
    frame=pd.read_csv(PR/'linear_oof.csv',float_precision='round_trip')
    check(frame.source_row_id.is_unique and np.array_equal(frame.source_row_id,d.x.index)
          and np.array_equal(frame.fold,d.fold),'Linear alignment')
    result={a:frame[a].to_numpy() for a in [linear.MED,*LIN]}
    for k in OUTER:
        t,v=parts(d,k)
        check(np.all(result[linear.MED][v]==np.median(d.y[t])),'Training median')
    return result

def assemble(d,rows,jobs):
    preds=archived_linear(d)
    preds.update({a:np.full(len(d.y),np.nan) for a in [*BOOST,*JOINT.values()]})
    visited=np.zeros(len(d.y),int)
    trace=[]
    for k in OUTER:
        t,v=parts(d,k)
        visited[v]+=1
        fitted={s:fit.heldout(fit.folder(k,s),s,v) for kk,s in jobs if kk==k}
        for s,p in fitted.items():
            if s[0] in LIN:
                np.testing.assert_allclose(p,preds[s[0]][v],rtol=0,atol=TOL)
        for a in BOOST:
            preds[a][v]=fitted[fit.choose(rows,k,arm=a)]
        for plan,name in JOINT.items():
            s=fit.choose(rows,k,plan)
            preds[name][v]=fitted[s]
            if s==fit.choose(rows,k,arm=s[0]):
                np.testing.assert_allclose(preds[name][v],preds[s[0]][v],rtol=0,atol=TOL)
            trace.append(dict(fold=k,plan=plan,model_id=fit.stem(k,s),arm=s[0],draw=s[1],rounds=s[2],
                         same_as_primary=s==fit.choose(rows,k),validation_n=len(v),train_n=len(t)))
    check(np.all(visited==1) and set(preds)==set(NAMES) and np.isfinite(list(preds.values())).all(),'OOF incomplete')
    return preds,trace

def summaries(d,preds):
    by_arm=[]; gains=[]; pairs=[]
    for k in (0,*OUTER):
        ix=np.arange(len(d.y)) if k==0 else parts(d,k)[1]
        m={}
        for a in NAMES:
            stats=scores(d,preds[a][ix],ix)
            m[a]=stats['mae_rm']
            by_arm.append(dict(scope='pooled' if k==0 else 'fold',fold=k,model=a,**stats))
        for f in ('Linear',*FAMILIES):
            names=[f+'_'+s for s in ('raw_L2','log_L2','raw_L1','log_L1')]
            val=contrast(dict(fold=k,family=f),[m[a] for a in names])
            errors=[abs(preds[a][ix]-d.y[ix]) for a in names]
            paired=(errors[0]-errors[1])-(errors[2]-errors[3])
            check(abs(val['difference_rm']-paired.mean())<TOL,'Paired contrast')
            gains.append(val)
        for i,a in enumerate(NAMES):
            for b in NAMES[i+1:]:
                diff=abs(preds[a][ix]-d.y[ix])-abs(preds[b][ix]-d.y[ix])
                check(abs(diff.mean()-(m[a]-m[b]))<TOL,'Paired MAE')
                pairs.append(dict(fold=k,first=a,second=b,first_minus_second_mae_rm=diff.mean(),
                                  first_closer=int((diff<0).sum()),equal=int((diff==0).sum()),second_closer=int((diff>0).sum())))
    return pd.DataFrame(by_arm),pd.DataFrame(gains),pd.DataFrame(pairs)

def aligned(d):
    frame=get(7,'oof',private=True)
    check(frame.source_row_id.is_unique and np.array_equal(frame.source_row_id,d.x.index)
          and np.array_equal(frame.fold,d.fold),'OOF alignment')
    return {a:frame[a].to_numpy() for a in NAMES}

def run(workers):
    guard()
    d=sample()
    rows=choices()
    state(7,'rechecking_choices',curves=10368)
    ids=[z for k in SCOPES for z in verify_selection(k,rows)]
    check(len(ids)==len(set(ids))==10368,'Repeated curves')
    jobs,refit=refits(rows)
    registry=[]
    def note(job,info):
        k,s=job
        registry.append(dict(fold=k,model_id=info['label'],role=info['role'],arm=s[0],draw=s[1],rounds=s[2],
            fit_n=info['n_train'],reload_gap_rm=info['reload_gap_rm'],trim_gap_rm=info['trim_gap_rm'],
            model_sha256=info['files'][info['filename']],encoder_sha256=info['files']['encoder.json']))
        state(7,'refitting',curves=10368,completed=len(registry),goal=len(jobs)+1)
    pool_map(fit.fit_job,jobs,workers,note)
    guard()
    preds,trace=assemble(d,rows,jobs)
    table(7,'oof',dict(source_row_id=d.x.index.to_numpy(),fold=d.fold,**preds),private=True)
    restored=aligned(d)
    for a in NAMES:np.testing.assert_array_equal(restored[a],preds[a])
    metrics,gains,pairs=summaries(d,restored)
    pooled=table(7,'pooled_scores',metrics[metrics.fold==0])
    table(7,'fold_scores',metrics[metrics.fold!=0])
    table(7,'scale_loss_contrasts',gains)
    table(7,'paired_mae',pairs)
    spread=pairs[pairs.fold!=0].groupby(['first','second']).first_minus_second_mae_rm.agg(
        min_gap_rm='min',max_gap_rm='max',folds_first_better=lambda z:(z<0).sum(),tied_folds=lambda z:(z==0).sum()).reset_index()
    table(7,'fold_spread',spread)
    table(7,'joint_trace',trace)
    check(len(pooled)==21 and len(metrics)==126 and len(gains)==24 and len(spread)==210 and len(trace)==20,'Summary coverage')
    check(np.all(pooled.rows==21940) and np.isfinite(metrics.select_dtypes('number')).all().all(),'Scoring')
    guard()
    dev=(0,refit)
    note(dev,fit.fit_job(dev))
    check(len(registry)==len(jobs)+1 and all(max(r['reload_gap_rm'],r['trim_gap_rm'])<TOL for r in registry),'Refit audit')
    table(7,'model_index',sorted(registry,key=lambda row:row['model_id']))
    put(out(7)/'development_refit.json',dict(arm=refit[0],draw=refit[1],rounds=refit[2],model_id=fit.stem(0,refit),
        source='Full-development inner selection',validation_score=None,params=pilot.get_params(*refit[:2]) if refit[1] else {}))
    artifacts=[local(7)/'oof.csv',*[local(7)/f'choices_s{k}.json' for k in SCOPES],
               *[path for k,s in [*jobs,dev] for path in fit.archive_paths(fit.folder(k,s))]]
    seal(7,dict(curves=len(ids),checkpoints=len(ids)*len(GRID),development_rows=len(d.y),model_count=len(registry),
         joint_mae_rm=float(pooled.loc[pooled.model==JOINT['primary'],'mae_rm'].iloc[0]),refit_arm=refit[0],
         evaluated_pipelines=16,code=hashfile(Path(__file__)),model_code=fit.version()),artifacts)
