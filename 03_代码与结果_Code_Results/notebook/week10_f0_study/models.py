"""Model files, encoders and reproducibility checks on the development data only."""
from .common import *
from week10_f0_pilot.recipe import encode
from .search import run_id

def setting(r):
    return (str(r['arm']),int(r['draw']),int(r['rounds']))

def stem(k,s):
    a,c,r=s
    check((a in LIN and c==r==0) or (a in BOOST and 1<=c<=48 and r in GRID),'Invalid pipeline')
    return f's{k}_{a}_d{c:02}_r{r}'

def version():
    return signature([run_id(),hashfile(Path(__file__)),hashfile(Path(pilot.SRC)/'recipe.py')])

def indices(d,k):
    t,v=parts(d,k)
    return t,v if k else t[:128]

def fit_one(d,t,v,s,weighted=False):
    a,c,r=s
    f,scale,loss=a.split('_')
    tr,va=d.x.iloc[t],d.x.iloc[v]
    meta0=dict(version=pilot.STAMP,columns=XCOL,categorical=NOM,ordinal=EDU,
             levels={h:sorted(tr[h].unique().tolist()) for h in NOM})
    if f=='Linear':
        fitted,p,info,terms=linear.regress(d,t,v,arms=[a],weighted=weighted)
        model=fitted[a]
        meta0.update(center=model.design.mean,terms=terms,rank=info['rank'])
        return model,meta0,p[a],0.
    A,B,m=pilot.features(tr,va,f)
    for x,z in ((tr,A),(va,B)):
        np.testing.assert_array_equal(encode(x,f,meta0),z)
    meta0.update(schema=m['schema_sha256'],unknown=m['unseen_nominal_cells'])
    horizon=GRID[-1] if f=='CatBoost' else r
    if not weighted:
        model=pilot.fit(a,c,A,d.y[t],horizon)
    else:
        kw=pilot.get_params(a,c)
        kw["iterations" if f=="CatBoost" else "n_estimators"]=horizon
        model=pilot.cls(f)(**kw)
        z=d.w[t]/d.w[t].mean()
        check(np.isfinite(z).all() and z.min()>0 and abs(z.mean()-1)<1e-12,'Survey weights')
        model.fit(A,np.log(d.y[t]) if scale=='log' else d.y[t],sample_weight=z,
                   **({'cat_features':NOM} if f=='CatBoost' else {}))
        if f=='CatBoost':
            check(model.get_cat_feature_indices()==[XCOL.index(q) for q in NOM] and model.feature_names_==XCOL
                  and model.get_all_params()['max_ctr_complexity']==4,'Weighted CatBoost columns')
            count=model.tree_count_
        else:
            check(model.n_features_in_==A.shape[1],'Weighted columns')
            count=model.get_booster().num_boosted_rounds() if f=='XGBoost' else model.booster_.current_iteration()
        check(count==horizon,'Weighted fit truncated')
    gap=0.
    if f=='CatBoost':
        prefix=pilot.rm(pilot.direct(model,B,f,r),a)
        staged=next(pilot.rm(raw,a) for k,raw in pilot.sequence(model,B,f) if k==r)
        if r<horizon:model.shrink(ntree_end=r)
        check(model.tree_count_==r,'Trim mismatch')
        raw=pilot.direct(model,B,f)
        estimate=pilot.rm(raw,a)
        gap=max(float(np.max(abs(q-estimate))) for q in (prefix,staged))
        check(gap<TOL,'Trim changed the prefix')
    else:
        estimate=pilot.rm(pilot.direct(model,B,f),a)
    check(estimate.shape==(len(v),),'Prediction shape')
    return model,meta0,estimate,gap

def store_model(base,s,model,recipe):
    base.mkdir(parents=True,exist_ok=True)
    a,c,r=s
    f=a.split('_')[0]
    put(base/'encoder.json',recipe)
    path=base/('model'+dict(Linear='.json',CatBoost='.cbm',XGBoost='.ubj',LightGBM='.txt')[f])
    if f=='Linear':put(path,dict(beta=model.beta,arm=a))
    else:pilot.dump_model(model,path,f)
    return path

def restore(base,s,path):
    recipe=meta(base/'encoder.json')
    a,c,r=s
    f=a.split('_')[0]
    check(recipe['version']==pilot.STAMP and recipe['columns']==XCOL and recipe['categorical']==NOM,'Encoder')
    if f=='Linear':
        par=meta(path)
        check(par['arm']==a,'Wrong linear parameters')
        m=linear.Fit(linear.Design(recipe['center'],recipe['levels']),np.asarray(par['beta']),a)
    else:m=pilot.reload_model(path,f)
    return m,recipe

def predict(saved,s,x):
    a=s[0]
    f=a.split('_')[0]
    model,recipe=saved
    if f=='Linear':return model.predict(x)
    encoded=encode(x,f,recipe)
    return pilot.rm(pilot.reloaded_predict(model,encoded,f),a)

def folder(k,s):
    return local(7)/'models'/stem(k,s)

def assure(base,expected):
    doc=meta(base/'model_record.json')
    check(all(doc[q]==v for q,v in expected.items()),'Model cache mismatch')
    check(all(hashfile(base/file)==h for file,h in doc['files'].items()),'Model file or predictions changed')
    return doc

def bootstrap(base,k,s,t,v,weighted=False,role='primary'):
    d=sample()
    trainhash=digest(d.x.index[t])
    validhash=digest(d.x.index[v])
    if role!='development_refit':
        check(np.intersect1d(t,v).size==0 and k in OUTER,'Validation overlap')
    else:
        check(k==0 and len(t)==len(d.y) and len(v)==128,'Refit probe only')
    identity=dict(label=stem(k,s),code=version(),train_hash=trainhash,check_hash=validhash,
                  weighted=weighted,role=role,setting=list(s))
    if (base/'model_record.json').is_file():return assure(base,identity)
    model,recipe,p,gap=fit_one(d,t,v,s,weighted)
    path=store_model(base,s,model,recipe)
    loaded=restore(base,s,path)
    p2=predict(loaded,s,d.x.iloc[v])
    reload_diff=float(np.max(abs(p-p2)))
    check(np.isfinite(p2).all() and reload_diff<TOL,'Reload mismatch')
    if s[0] not in LIN:check(np.array_equal(p,p2),'Native reload not identical')
    files=[path,base/'encoder.json']
    if k:
        npz(base/'validation.npz',pos=v,pred=p2)
        files.append(base/'validation.npz')
    info=dict(**identity,filename=path.name,files={path.name:hashfile(path) for path in files},
             n_train=len(t),n_checked=len(v),trim_gap_rm=gap,reload_gap_rm=reload_diff,
             normalised_training_weight=float(np.mean(d.w[t]/d.w[t].mean())) if weighted else 1.)
    put(base/'model_record.json',info)
    return assure(base,identity)

def heldout(base,s,v):
    doc=assure(base,dict(setting=list(s),code=version()))
    check(doc['role']!='development_refit','Cannot use development refit for OOF scores')
    with np.load(base/'validation.npz',allow_pickle=False) as z:
        check(np.array_equal(z['pos'],v),'OOF row mismatch')
        return z['pred']

def reload_fold(k,s):
    t,v=parts(sample(),k)
    check(k in OUTER,'Expected an outer model')
    base=folder(k,s)
    doc=assure(base,dict(setting=list(s),code=version(),train_hash=digest(sample().x.index[t]),
                         check_hash=digest(sample().x.index[v]),weighted=False))
    return restore(base,s,base/doc['filename'])

def fit_job(job):
    k,s=job
    d=sample()
    t,v=indices(d,k)
    return bootstrap(folder(k,s),k,s,t,v,role='outer' if k else 'development_refit')

def choose(rows,scope,plan='primary',arm=None):
    candidates=[r for r in rows if r['scope']==scope and r['plan']==plan and
                ((r['arm']==arm) if arm is not None else r['joint'])]
    check(len(candidates)==1,'Ambiguous choice')
    return setting(candidates[0])

def archive_paths(base):
    rec=base/'model_record.json'
    return [rec,*(base/v for v in meta(rec)['files'])]
