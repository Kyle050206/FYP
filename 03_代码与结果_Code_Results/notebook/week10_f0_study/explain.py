"""Exact nine-input Shapley effects for an explicit empirical reference.

One background row supplies all unspecified fields. The function being explained
returns RM, including exponentiation before averaging over references. An additional
log-scale decomposition is kept privately for log fits. No fitting or model selection.
"""
from itertools import combinations
from math import comb
from .common import *
from . import models as fit, diagnostics as diag

K=9
SUBSETS=np.arange(1<<K)
PAIR=list(combinations(range(K),2))
MASK=((SUBSETS[:,None]>>np.arange(K))&1).astype(bool)
SIZE=np.array([int(u).bit_count() for u in SUBSETS])
SEED=90831
BATCH=6

def effects(value):
    """Ordinary Shapley values and one full interaction index per unordered pair."""
    check(value.shape[1:]==(512,) and np.isfinite(value).all(),'Invalid coalition values')
    phi=np.empty((len(value),K))
    for i in range(K):
        a=1<<i
        s=SUBSETS[(SUBSETS&a)==0]
        w=np.array([1/(K*comb(K-1,n)) for n in SIZE[s]])
        phi[:,i]=(value[:,s|a]-value[:,s])@w
    pair=np.empty((len(value),len(PAIR)))
    for col,(i,j) in enumerate(PAIR):
        a,b=1<<i,1<<j
        s=SUBSETS[(SUBSETS&(a|b))==0]
        w=np.array([1/((K-1)*comb(K-2,n)) for n in SIZE[s]])
        pair[:,col]=(value[:,s|a|b]-value[:,s|a]-value[:,s|b]+value[:,s])@w
    check(np.max(abs(value[:,0]+phi.sum(axis=1)-value[:,-1]))<TOL,'Shapley reconstruction')
    return phi,pair

def panel(d,k):
    train,v=parts(d,k)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,k,0]))
    idx=np.sort(np.concatenate([rng.choice(v[d.dec[v]==i],12,replace=False) for i in range(1,11)]))
    rng=np.random.default_rng(np.random.SeedSequence([SEED,k,1]))
    rank=train[np.argsort(d.y[train],kind='stable')]
    refs=np.concatenate([rng.choice(block,2,replace=False) for block in np.array_split(rank,10)])
    check(np.isin(refs,train).all() and len(set(refs))==20 and len(set(idx))==120 and
          np.isin(idx,v).all() and not np.intersect1d(refs,idx).size,'Reference overlap')
    check(np.all(np.bincount(d.dec[idx],minlength=11)[1:]==12),'Unbalanced panel')
    return idx,refs

def plan(d,choices,pairs):
    jobs=[]
    for k in OUTER:
        shared,refs=panel(d,k)
        for s in sorted({choices[view][k] for view in diag.KINDS}):
            views=tuple(view for view in diag.KINDS if choices[view][k]==s)
            pos=shared.copy()
            for view in views:
                block=pairs[view]
                loc=block.loc[block.fold==k,['case_pos','control_pos']].to_numpy(dtype=int).ravel()
                pos=np.union1d(pos,loc)
            check((d.fold[pos]==k).all() and not np.intersect1d(pos,refs).size,'Explaining in-sample rows')
            jobs.append((k,s,views,pos,refs,np.isin(pos,shared)))
    check(sum(len(z[2]) for z in jobs)==10,'Every view needs five fold models')
    return jobs

def coder(frame):
    # Unique integer codes only accelerate identical hybrid rows. Prediction
    # always receives the nine original raw fields and the saved training encoder.
    f0.verify_columns(frame)
    columns=[]
    multiplier=1
    for name in XCOL:
        z,lev=pd.factorize(frame[name],sort=False)
        check(z.min()>=0 and multiplier*len(lev)<np.iinfo(np.int64).max,'Invalid hybrid code')
        columns.append(z.astype('int64')*multiplier)
        multiplier*=len(lev)
    return np.column_stack(columns)

def coalitions(x,idx,refs,forecast,log=False):
    check(len(XCOL)==K and len(refs)==20 and len(idx)>0 and not np.intersect1d(idx,refs).size,'Coalition inputs')
    codes=coder(x)
    data={name:x[name].to_numpy() for name in XCOL}
    values=np.empty((len(idx),len(SUBSETS)))
    native=np.empty_like(values) if log else None
    rows_predicted=0
    for start in range(0,len(idx),BATCH):
        stop=min(len(idx),start+BATCH)
        rows=np.where(MASK[None,:,None,:],idx[start:stop,None,None,None],refs[None,None,:,None]).reshape(-1,K)
        keys=codes[rows,np.arange(K)].sum(axis=1)
        _,first,which=np.unique(keys,return_index=True,return_inverse=True)
        frame=pd.DataFrame({name:data[name][rows[first,j]] for j,name in enumerate(XCOL)})
        raw=forecast(frame)
        check(raw.shape==(len(frame),) and np.isfinite(raw).all(),'Unexpected hybrid output')
        pred=raw[which].reshape(stop-start,512,20)
        values[start:stop]=pred.mean(axis=2)
        if log:
            check(pred.min()>0,'Log model produced nonpositive RM')
            native[start:stop]=np.log(pred).mean(axis=2)
        rows_predicted+=len(first)
    baseline=forecast(x.iloc[refs])
    check(np.max(abs(values[:,0]-baseline.mean()))<TOL,'Inconsistent reference mean')
    check(np.max(abs(values[:,-1]-forecast(x.iloc[idx])))<TOL,'Full coalition mismatch')
    if log:check(np.max(abs(native[:,0]-np.log(baseline).mean()))<TOL,'Inconsistent log reference')
    return values,native,rows_predicted

def paths(k,s):
    base=local(9)/'shapley'/fit.stem(k,s)
    return base.with_suffix('.npz'),base.with_suffix('.json')

def signature_for(job):
    k,s,views,idx,refs,main=job
    return dict(fold=k,setting=list(s),views=list(views),source=hashfile(fit.folder(k,s)/'model_record.json'),
                oof=hashfile(local(7)/'oof.csv'),code=hashfile(Path(__file__)),positions=digest(idx),
                reference=digest(refs),main=digest(idx[main]),seed=SEED)

def load_job(job):
    k,s,views,idx,refs,main=job
    path,record=paths(k,s)
    stamp=meta(record)
    check(stamp['identity']==signature_for(job) and hashfile(path)==stamp['archive'],'Explanation changed')
    with np.load(path,allow_pickle=False) as z:
        data={q:z[q] for q in z.files}
    for name,key in [('idx',idx),('refs',refs),('main',main)]:np.testing.assert_array_equal(data[name],key)
    check(data['phi'].shape==(len(idx),9) and data['interaction'].shape==(len(idx),36),'Missing explanations')
    check(np.max(abs(data['phi'].sum(axis=1)+data['values'][:,0]-data['values'][:,-1]))<TOL,'Cached reconstruction')
    return data,stamp

def run_job(job):
    k,s,views,idx,refs,main=job
    path,record=paths(k,s)
    if record.exists():return load_job(job)[1]
    d=sample()
    model=fit.reload_fold(k,s)
    t,v=parts(d,k)
    forecast=lambda x:fit.predict(model,s,x)
    restored=forecast(d.x.iloc[v])
    check((d.fold[idx]==k).all() and np.isin(refs,t).all(),'Invalid fold')
    saved=fit.heldout(fit.folder(k,s),s,v)
    gap=np.max(abs(restored-saved))
    check(gap<TOL,'Fold model changed')
    values,native,n=coalitions(d.x,idx,refs,forecast,'_log_' in s[0])
    phi,pairs=effects(values)
    extra={}
    if native is not None:
        logphi,logpairs=effects(native)
        extra=dict(log_values=native,log_phi=logphi,log_interaction=logpairs)
    oof=saved[np.searchsorted(v,idx)]
    residual=float(np.max(abs(values[:,0]+phi.sum(axis=1)-oof)))
    check(residual<TOL,'RM attribution differs from saved predictions')
    npz(path,idx=idx,refs=refs,main=main,values=values,phi=phi,interaction=pairs,**extra)
    put(record,dict(identity=signature_for(job),archive=hashfile(path),max_gap_rm=residual,
                    reload_gap_rm=gap,rows=len(idx),main_rows=int(sum(main)),hybrid_evaluations=n,
                    coalition_entries=len(idx)*512,reference_mean_rm=values[0,0]))
    return load_job(job)[1]

def paired_differences(data,block):
    idx=data['idx']
    a=np.searchsorted(idx,block.case_pos.to_numpy(dtype=int))
    b=np.searchsorted(idx,block.control_pos.to_numpy(dtype=int))
    check(np.array_equal(idx[a],block.case_pos) and np.array_equal(idx[b],block.control_pos),'Missing case')
    delta=data['phi'][a]-data['phi'][b]
    dp=block.case_forecast.to_numpy()-block.control_forecast.to_numpy()
    check(np.all(abs(delta.sum(axis=1)-dp)<TOL),'Pair explanation does not sum to prediction gap')
    return delta,dp

def extract(jobs,d,names,pairs,base):
    shared=[];differences=[];sources=[]
    features=[f'phi_{i}' for i in range(9)]
    terms=[f'pair_{j}' for j in range(36)]
    for job in jobs:
        k,s,views,idx,refs,main=job
        data,r=load_job(job)
        for view in views:
            yhat=base[names[view]][idx]
            np.testing.assert_allclose(data['values'][:,-1],yhat,rtol=0,atol=TOL)
            err=np.max(abs(data['phi'].sum(axis=1)+data['values'][:,0]-yhat))
            check(err<TOL,'OOF explanation drift')
            tags=dict(view=view,arm=s[0],fold=k)
            sources.append(dict(**tags,model_id=fit.stem(k,s),baseline_rm=r['reference_mean_rm'],
                max_reconstruction_gap_rm=err,fold_reload_gap_rm=r['reload_gap_rm'],sample_n=int(main.sum()),
                train_reference_n=len(refs),subsets=512,model_record_sha256=r['identity']['source'],
                reference_hash=r['identity']['reference'],panel_hash=r['identity']['main']))
            v=idx[main]
            panel_df=pd.DataFrame(data['phi'][main],columns=features)
            panel_df[terms]=data['interaction'][main]
            panel_df=panel_df.assign(**tags,pos=v,decile=d.dec[v],prediction_rm=yhat[main],reference_rm=r['reference_mean_rm'])
            shared.append(panel_df)
            block=pairs[view].loc[pairs[view].fold.eq(k)]
            delta,dp=paired_differences(data,block)
            differences.append(pd.DataFrame(delta,columns=features).assign(**tags,prediction_gap_rm=dp))
    panel_df=pd.concat(shared,ignore_index=True)
    matched=pd.concat(differences,ignore_index=True)
    for view in diag.KINDS:
        z=panel_df[panel_df['view'].eq(view)]
        check(len(z)==600 and z.pos.is_unique and len(matched[matched['view'].eq(view)])==len(pairs[view]),'Panel size')
    check(len(sources)==10 and all(p['sample_n']==120 for p in sources),'Fold sources')
    check(pd.DataFrame(sources).groupby('fold')[['reference_hash','panel_hash']].nunique().eq(1).all().all(),'Different reference schemes')
    return panel_df,matched,sources

def feature_label(frame,col):
    if col=='Age':
        return pd.cut(frame.Age,[-np.inf,24,34,44,54,np.inf],labels=['≤24','25–34','35–44','45–54','55+']).astype(str)
    if col=='State':return frame[col].map(diag.STATES)
    if col=='Strata':return frame[col].map({1:'Urban',2:'Rural'})
    if col=='Sex':return frame[col].map({1:'Male',2:'Female'})
    if col=='Ethnic_Group':return frame[col].map({1:'Bumiputera',2:'Chinese',3:'Indian',4:'Other ethnic groups'})
    if col=='Industry_Section':return frame[col].map(diag.MSIC)
    return frame[col].astype(str)

def summarize(d,panel_df,matched,sources):
    imp=[];direction=[];interactions=[];matched_means=[]
    for (view,arm),block in panel_df.groupby(['view','arm'],sort=True):
        tags=dict(view=view,arm=arm,fold_count=block.fold.nunique(),sample_n=len(block))
        raw=d.x.iloc[block.pos.to_numpy()].reset_index(drop=True)
        diff=matched[(matched['view']==view)&(matched.arm==arm)]
        for j,name in enumerate(XCOL):
            val=block[f'phi_{j}'].to_numpy()
            imp.append(dict(**tags,feature=name,mean_abs_rm=np.mean(abs(val)),mean_rm=val.mean(),
                            median_rm=np.median(val),positive_pct=100*np.mean(val>0)))
            levels=feature_label(raw,name)
            check(not levels.isna().any(),'Unlabelled levels')
            for lvl in sorted(levels.unique()):
                z=val[(levels==lvl).to_numpy()]
                direction.append(dict(**tags,feature=name,level=lvl,n=len(z),mean_rm=z.mean(),
                                      median_rm=np.median(z),mean_abs_rm=np.mean(abs(z))))
            if len(diff):
                dv=diff[f'phi_{j}']
                matched_means.append(dict(view=view,arm=arm,n_pairs=len(diff),feature=name,
                       case_minus_control_rm=dv.mean(),median_delta_rm=dv.median(),
                       mean_prediction_gap_rm=diff.prediction_gap_rm.mean()))
        for h,(i,j) in enumerate(PAIR):
            v=block[f'pair_{h}'].to_numpy()
            interactions.append(dict(**tags,first=XCOL[i],second=XCOL[j],mean_abs_rm=abs(v).mean(),mean_rm=v.mean()))
    st=pd.DataFrame(imp)
    pt=pd.DataFrame(interactions)
    check(st.groupby(['view','arm']).size().eq(9).all() and pt.groupby(['view','arm']).size().eq(36).all(),'Incomplete effects')
    for key,df in [('feature_contributions',st),('pair_interactions',pt)]:
        table(9,key,df.sort_values(['view','arm','mean_abs_rm'],ascending=[True,True,False]))
    dr=table(9,'feature_levels_all',direction,private=True)
    table(9,'feature_levels',dr.loc[dr.n>=20])
    means=pd.DataFrame(matched_means,columns=['view','arm','n_pairs','feature','case_minus_control_rm','median_delta_rm','mean_prediction_gap_rm'])
    for _,g in means.groupby(['view','arm']):
        check(abs(g.case_minus_control_rm.sum()-g.mean_prediction_gap_rm.iloc[0])<TOL,'Paired mean reconciliation')
    table(9,'matched_contributions_all',means,private=True)
    table(9,'matched_contributions',means[means.n_pairs.ge(20)])
    table(9,'explanation_audit',sources)
    table(9,'panel',panel_df,private=True)
    table(9,'pair_gaps',matched,private=True)

def run(d,base,names,choices,pairs,workers):
    jobs=plan(d,choices,pairs)
    n=0
    def progress(job,record):
        nonlocal n
        check(record['max_gap_rm']<TOL and record['main_rows']==120,'Unverified explanation')
        n+=1
        state(9,'explaining',completed=n,goal=len(jobs))
    state(9,'explaining',completed=0,goal=len(jobs))
    pool_map(run_job,jobs,min(workers,5),progress)
    check(n==len(jobs),'Incomplete Shapley coverage')
    panel_df,matched,sources=extract(jobs,d,names,pairs,base)
    summarize(d,panel_df,matched,sources)
    files=[p for k,s,*_ in jobs for p in paths(k,s)]
    return files,dict(unique_outer_models=len(jobs),panel_per_view=600,references_per_fold=20,
        subsets=512,pair_indices=36,max_reconstruction_rm=max(v['max_reconstruction_gap_rm'] for v in sources),
        max_reload_gap_rm=max(v['fold_reload_gap_rm'] for v in sources))
