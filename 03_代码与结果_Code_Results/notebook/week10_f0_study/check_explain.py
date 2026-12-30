"""Offline tests for nine-input Shapley, using artificial functions only."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import common as c,explain as e,diagnostics as diag

def check_math(d):
    # Known solution for a 2-variable interaction with all other players redundant.
    z=e.MASK.astype(float)
    x=200+3*z[:,0]+4*z[:,8]+6*z[:,0]*z[:,8]
    phi,pair=e.effects(x[None,:])
    np.testing.assert_allclose(phi[0],[6,0,0,0,0,0,0,0,7],atol=1e-10)
    expected=np.zeros(36)
    expected[e.PAIR.index((0,8))]=6
    np.testing.assert_allclose(pair[0],expected,atol=1e-10)
    idx,refs=e.panel(d,2)
    def forecast(frame):
        return np.exp(6+frame.Age.to_numpy()*.02+frame[c.EDU].to_numpy()*.12)
    values,native,n=e.coalitions(d.x,idx[:7],refs,forecast,True)
    assert n<=7*512*20
    # Compare the deduplicated hybrid evaluations to a direct 512 x 20 construction.
    codes=np.where(e.MASK[:,None,:],idx[0],refs[None,:,None]).reshape(-1,9)
    frame=pd.DataFrame({name:d.x[name].to_numpy()[codes[:,j]] for j,name in enumerate(c.XCOL)})
    manual=forecast(frame).reshape(512,20)
    np.testing.assert_allclose(values[0],manual.mean(axis=1),atol=1e-10,rtol=0)
    np.testing.assert_allclose(native[0],np.log(manual).mean(axis=1),atol=1e-10,rtol=0)
    assert np.max(abs(e.effects(native)[1]))<1e-10
    assert np.max(abs(e.effects(values)[1]))>1.
    assert abs(np.exp(native[0,0])-values[0,0])>1.

def check_views(d):
    rows=[]
    for k in c.SCOPES:
        for a in c.ARMS:
            rows.append(dict(scope=k,plan='primary',arm=a,joint=a==c.BOOST[k%2],draw=2,rounds=200))
    noise=np.arange(len(d.y))
    base={c.BOOST[0]:d.y*np.where(noise%3==0,.60,.95)}
    base[diag.JOINT]=np.where(d.fold%2==0,base[c.BOOST[0]],d.y*np.where(noise%4==0,.59,1.04))
    names,spec,pairs=diag.analyse(d,rows,base)
    jobs=e.plan(d,spec,pairs)
    assert len(jobs)==8 and all(len(pairs[key]) for key in diag.KINDS)
    def synthetic(job):
        k,s,views,idx,refs,main=job
        p=base[names[views[0]]][idx]
        phi=np.zeros((len(idx),9))
        phi[:,0]=p-2000.
        return dict(idx=idx,main=main,refs=refs,values=np.column_stack([np.full(len(idx),2000.),p]),
                    phi=phi,interaction=np.zeros((len(idx),36))),dict(reference_mean_rm=2000.,reload_gap_rm=0.,
                    identity=dict(source='unit',reference=c.digest(refs),main=c.digest(idx[main])))
    with patch.object(e,'load_job',synthetic):
        data=e.extract(jobs,d,names,pairs,base)
        e.summarize(d,*data)
    assert len(c.get(9,'feature_contributions'))==27
    assert len(c.get(9,'pair_interactions'))==108
    assert len(c.get(9,'deciles'))==40
    assert len(c.get(9,'panel',True))==1200
    assert len(c.get(9,'pair_gaps',True))==sum(map(len,pairs.values()))
    t=diag.detail(d,np.full_like(d.y,3000.))
    assert len(diag.match(t)[0])==0
    assert diag.wage_bins(t)[0].rows.sum()==2*len(d.y)
    return names,spec,pairs,base

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='f0-diagnostics-') as tmp:
        with patch.object(c,'PUBLIC',Path(tmp)/'tables'),patch.object(c,'PRIVATE',Path(tmp)/'private'):
            d=c.sample()
            check_math(d)
            check_views(d)
            print('PASS | known interaction, brute-force hybrids, RM/log distinction, matching, shared panels, mixed arms. No fitting.')
