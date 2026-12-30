"""Exercise Task 8 from mock predictions in a temporary directory. No training."""
from . import task8 as t, common as c
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

def exercise(tmp):
    d=c.sample()
    gf=t.group_cache()
    assert t.repeats(d,gf)[0]['cross_groups_after']==0
    rows=[]
    base={}
    for k in c.SCOPES:
        for a in c.ARMS:
            s=(a,0,0) if a in c.LIN else (a,1,100)
            joint=c.BOOST[3] if k in (0,2,4) else c.LIN[2]
            rows.append(dict(arm=a,plan='primary',scope=k,joint=a==joint,draw=s[1],rounds=s[2],
                             inner1_rm=0.,inner2_rm=0.,inner3_rm=0.))
            base[a]=np.full(len(d.y),2400.)
    base[t.JOINT]=np.full(len(d.y),2320.)
    preferred,plan,expected,jobs=t.reference_jobs(rows)
    assert len(jobs)==73 and len(expected)==60 and len(plan)==15
    for job in jobs:
        train,v=t.membership(d,gf,job)
        assert not np.intersect1d(train,v).size
        if job[0]==t.CAL:
            assert not np.any(d.fold[train]==job[1]) and not np.any(d.fold[v]==job[1])
            p=2000.+v%17
            c.npz(t.path_for(job)/'crossfit.npz',pos=v,pred=p)
            expected[job]=np.mean(abs(d.y[v]-p))
        if job[0]==t.GROUP:
            assert not np.intersect1d(d.exact[train],d.exact[v]).size
        for ix in (train,v):assert set(d.x.iloc[ix][c.EDU])=={1,2,3,4}
    f=c.linear.factors(np.array([2.,3.,4.]),np.ones(3))
    assert f['fallback'] and f['factors']==[3.]*5
    one=next(iter(expected))
    alt=expected.copy()
    alt[one]+=1.
    try:t.recover(d,one[1],one[2],alt)
    except ValueError as e:assert 'Selected inner scores differ' in str(e)
    else:raise AssertionError('Altered MAE accepted')
    g=np.zeros(len(d.y));cond=g.copy()
    for k in c.OUTER:
        train,v=c.parts(d,k)
        pv=2000.+train%17
        rawratio=d.y[train]/pv
        bins=np.quantile(np.log(pv),[.2,.4,.6,.8])
        g[v]=2400.*rawratio.mean()
        cond[v]=2400.*rawratio[np.log(pv)>=bins[-1]].mean()
    pd.DataFrame(dict(source_row_id=d.x.index,OLS_log_global_Duan=g,OLS_log_conditional=cond)).to_csv(tmp/'linear_oof.csv',index=False)
    with patch.object(t,'PR',tmp):
        corrected,audit=t.calibration(d,rows,base,expected)
    assert len(audit)==20
    with patch.object(t.fit,'heldout',lambda folder,setting,v:np.full(len(v),2500.)):
        variants,registry=t.reconstruct(d,gf,plan,preferred)
    assert len(registry)==15 and len(variants)==3
    frame,slices=t.evaluate(d,base,{**corrected,**variants},gf,preferred)
    assert len(frame)==132 and len(slices)==6
    assert all(x['n']==237 for x in slices if x['subset']=='original_cross_fold')
    m,v=t.weight_breakdown(d,base[t.JOINT],'mock')
    assert len(m)==d.x.State.nunique()
    assert abs(v['state_mix_rm']+v['within_state_rm']-v['total_rm'])<1e-9
    c.table(8,'paired',frame)
    c.table(8,'factor_check',audit)
    print('PASS | mock sensitivities, fold isolation, grouping, calibration, fallback, tamper check, weight reconciliation. No fitting.')

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='f0-fixture-') as tmp:
        tmp=Path(tmp)
        with patch.object(c,'PUBLIC',tmp/'tables'),patch.object(c,'PRIVATE',tmp/'private'):
            exercise(tmp)
