"""Task 7. Run one curve per training set, pipeline and draw, then lock inner choices."""
from .common import *
from week10_f0_pilot.controller import validate as pilot_record

@lru_cache(maxsize=1)
def run_id():
    return signature(dict(contract=study_contract(),driver=hashfile(Path(__file__)),metric='unrounded RM MAE',grid=GRID))

def jobs(scopes):
    return [(k,j,a,c) for k in scopes for j in (1,2,3) for a in BOOST for c in range(1,49)]

def filename(key):
    k,j,a,c=key
    return local(7)/'curves'/f's{k}_i{j}'/f'{a}_d{c:02}.json'

def identity(key):
    return dict(key=list(key),study=run_id())

def accept(z,key):
    check(z['key']==list(key) and z['study']==run_id() and z['digest']==signature({a:b for a,b in z.items() if a!='digest'}),'Curve identity or hash mismatch')
    k,j,arm,c=key
    spec=next(m for m in S['inner_splits'] if (m['scope'],m['inner'])==(k,j))
    check(z['train_id_hash']==spec['train_hash'] and z['valid_id_hash']==spec['validation_hash'],'Curve fold mismatch')
    m=z['mae']
    check(len(m)==51 and min(m)>=0 and np.isfinite(m).all() and z['count']==GRID[-1],'Invalid curve')
    check(z['pilot']==(k==1 and c<=2),'Ineligible pilot result')
    check(z['curve_s']>0 and z['peak_mib']>0,'Missing compute profile')
    return z

def commit(key,enc,metrics,time_s,mem,pilot_origin=False):
    z=dict(**identity(key),**{q:enc[q] for q in ['train_id_hash','valid_id_hash','schema_sha256']},
           pilot=pilot_origin,count=GRID[-1],mae=list(metrics),curve_s=time_s,peak_mib=mem)
    z['digest']=signature(z)
    put(filename(key),accept(z,key))
    return time_s

def reuse(encoding,save):
    by={(r['inner'],r['family']):r for r in encoding.to_dict('records') if r['scope']==1}
    stages=pd.read_csv(pilot.REPORT/'staged_scores.csv',float_precision='round_trip').set_index(['key','rounds'])
    check(stages.index.is_unique and len(stages)==3672,'Pilot IDs')
    for lab,(j,a,c) in pilot.KEYS.items():
        key=(1,j,a,c)
        z=pilot_record(lab)
        m=by[j,a.split('_')[0]]
        check(all(z[q]==m[q] for q in ('n_train','n_valid','train_id_hash','valid_id_hash','width','schema_sha256','ordered_education')),'Pilot encoding changed')
        check(np.array_equal(stages.loc[lab].loc[list(GRID),'mae_rm'].to_numpy(),z['mae']),'Pilot MAEs changed')
        if save and not filename(key).exists():
            commit(key,z,z['mae'],z['curve_s'],z['peak_mib'],True)
        if filename(key).exists():
            check(accept(meta(filename(key)),key)['mae']==z['mae'],'Cached pilot MAEs differ')

@lru_cache(maxsize=1)
def matrices(k,j,family):
    d=sample()
    t,v=split(k,j)
    a,b,m=pilot.features(d.x.iloc[t],d.x.iloc[v],family)
    return a,b,m,d.y[t],d.y[v]

def calculate(key):
    k,j,arm,c=key
    check(not filename(key).exists() and not (k==1 and c<=2),'Duplicate job')
    f=arm.split('_')[0]
    start=time.monotonic()
    a,b,m,y,u=matrices(k,j,f)
    model=pilot.fit(arm,c,a,y,4800)
    losses=[]
    for i,(r,raw) in enumerate(pilot.sequence(model,b,f)):
        pred=pilot.rm(raw,arm)
        check(r==GRID[i] and pred.shape==u.shape,'Grid alignment')
        losses.append(float(np.mean(abs(pred-u))))
    check(len(losses)==len(GRID),'Incomplete curve')
    tail=pilot.rm(pilot.direct(model,b,f),arm)
    check(np.max(abs(pred-tail))<TOL and abs(np.mean(abs(tail-u))-losses[-1])<TOL,'Terminal prediction mismatch')
    return commit(key,m,losses,time.monotonic()-start,pilot.rss())

def schedule(key):
    k,j,a,c=key
    fam=a.split('_')[0]
    # Interleave families and depths. This affects wall time only, never the candidate order.
    return (c,k,j,BOOST.index(a)%4,FAMILIES.index(fam))

def collect(scopes,workers,base):
    tasks=jobs(scopes)
    pending=[]
    for key in tasks:
        file=filename(key)
        if not file.is_file():pending.append(key)
        else:accept(meta(file),key)
    start=time.monotonic()
    orig=base+len(tasks)-len(pending)
    phase='outer_inner' if base==0 else 'development_inner'
    n=orig
    def mark():
        state(7,phase,curves=n,goal=10368,reused=72,workers=workers,run_seconds=time.monotonic()-start,new_curves=n-orig)
        if n==orig or n%120==0 or n==base+len(tasks):print(timestamp(),phase,n,'/ 10368',flush=True)
    def done(key,spent):
        nonlocal n
        n+=1
        if n%6==0:mark()
    mark()
    if pending:pool_map(calculate,sorted(pending,key=schedule),workers,done)
    check(n==base+len(tasks),'Some curves are missing')
    mark()

def optimize(mean,draws,limit):
    # Same checkpoint and same candidate index across all three inner folds.
    eligible=mean[:draws,:GRID.index(limit)+1]
    row,col=np.unravel_index(eligible.T.argmin(),eligible.T.shape)
    return int(col+1),GRID[row],float(eligible[col,row])

def decisions(k,cube,linear_scores):
    check(cube.shape==(12,48,3,51) and np.isfinite(cube).all() and cube.min()>=0,'Score array')
    check(list(ARMS)==P['analysis']['candidate_order'],'Arm order')
    result=[]
    for label,(draws,cap) in PLAN.items():
        rows=[]
        for arm in ARMS:
            if arm in LIN:
                z=linear_scores[arm]
                c,r,avg=0,0,float(np.mean(z))
            else:
                m=cube[BOOST.index(arm)]
                c,r,avg=optimize(m.mean(axis=1),draws,cap)
                z=m[c-1,:,GRID.index(r)]
                check(avg==float(np.mean(z)),'Inconsistent inner means')
            check(len(z)==3 and np.isfinite(z).all() and min(z)>=0,'Inner score')
            params=pilot.get_params(arm,c) if c else {}
            rows.append(dict(scope=k,plan=label,arm=arm,draw=c,rounds=r,inner_mae_rm=avg,
                inner1_rm=z[0],inner2_rm=z[1],inner3_rm=z[2],at_lower=(r==GRID[0]),at_upper=(r==cap),
                params=canonical(params)))
        win=min(rows,key=lambda row:(row['inner_mae_rm'],ARMS.index(row['arm']),row['rounds'],row['draw']))
        for row in rows:row['joint']=row is win
        result.extend(rows)
    return result

def freeze(k,encoding):
    schemas={(int(r['inner']),r['family']):r['schema_sha256'] for r in encoding.to_dict('records') if r['scope']==k}
    cube=np.full((12,48,3,51),np.nan)
    records=[]
    for key in jobs([k]):
        _,j,a,c=key
        z=accept(meta(filename(key)),key)
        check(z['schema_sha256']==schemas[j,a.split('_')[0]],'Wrong encoder')
        cube[BOOST.index(a),c-1,j-1]=z['mae']
        records.append(dict(scope=k,inner=j,arm=a,draw=c,from_pilot=z['pilot'],wall_s=z['curve_s'],peak_mib=z['peak_mib'],
                            checksum=z['digest'],**dict(zip((f'mae_{r}' for r in GRID),z['mae']))))
    frame=pd.read_csv(PUB/'linear_inner.csv',float_precision='round_trip')
    block=frame[frame.scope==k].pivot(index='inner',columns='arm',values='mae_rm')
    check(list(block.index)==[1,2,3] and set(block.columns)==set(LIN),'Linear scores missing')
    rows=decisions(k,cube,{a:block[a].to_numpy() for a in LIN})
    path=local(7)/f'choices_s{k}.json'
    payload=dict(study=run_id(),scope=k,curves=signature([r['checksum'] for r in records]),rows=rows)
    if path.is_file():check(canonical(meta(path))==canonical(payload),'A frozen choice changed')
    else:put(path,payload)
    table(7,f'inner_curves_s{k}',records)
    # Calculate all matched-draw, matched-round comparisons. The 3 folds are paired too.
    effects=[]
    for f in FAMILIES:
        ix=[BOOST.index(f+'_'+s) for s in ('raw_L2','log_L2','raw_L1','log_L1')]
        m=cube[ix].mean(axis=2)
        for c in range(48):
            for h,r in enumerate(GRID):
                effects.append(contrast(dict(scope=k,family=f,draw=c+1,rounds=r),m[:,c,h]))
    check(len(effects)==3*48*51,'Matched grid')
    table(7,f'paired_grid_s{k}',effects)
    return rows

def contrast(tags,vals):
    u,v,x,y=vals
    return dict(**tags,raw_L2=u,log_L2=v,raw_L1=x,log_L1=y,gain_L2_rm=u-v,gain_L1_rm=x-y,
                difference_rm=(u-v)-(x-y))

def run(workers):
    verify_pilot()
    guard()
    design=table(7,'input_contracts',verify_design())
    reuse(design,True)
    collect(OUTER,workers,0)
    choices=[entry for k in OUTER for entry in freeze(k,design)]
    table(7,'outer_choices_locked',choices)
    collect([0],workers,8640)
    choices+=freeze(0,design)
    check(len(choices)==384 and sum(q['joint'] for q in choices)==24,'Choices')
    choice=table(7,'inner_choices',choices)
    table(7,'joint_selections',choice[choice.joint])
    check(len(list((local(7)/'curves').glob('*/*.json')))==10368,'Cache count')
    put(out(7)/'design.json',dict(**study_contract(),run=run_id(),checkpoints=GRID,plans=PLAN,primary='primary',
         inner_curves=10368,slots=528768,from_pilot=72,scope_zero='full development refit selection only',
         frozen={k:hashfile(local(7)/f'choices_s{k}.json') for k in SCOPES}))
    state(7,'decisions_locked',curves=10368)
    return choices
