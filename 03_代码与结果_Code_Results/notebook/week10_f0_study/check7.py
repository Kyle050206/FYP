"""Run offline with python -m week10_f0_study.check7. No model fitting or study writes."""
from . import task7 as t, common as c, search as s
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

def check_selection():
    linear=pd.read_csv(c.PUB/'linear_inner.csv',float_precision='round_trip')
    rng=np.random.default_rng(4513)
    locked=[]
    for k in c.SCOPES:
        raw=rng.uniform(720.,970.,(12,48,3,51))
        raw[3,47,:,50]=600.
        raw[2,10,:,0]=700.
        raw[2,16,:,0]=700.
        raw[2,9,:,1]=700.
        if k==3:raw+=2000
        z=linear[linear.scope==k].pivot(index='inner',columns='arm',values='mae_rm')
        rows=s.decisions(k,raw,{a:z[a].to_numpy() for a in c.LIN})
        if k!=3:
            assert t.fit.choose(rows,k)==(c.BOOST[3],48,4800)
            assert t.fit.choose(rows,k,'cap1200')==(c.BOOST[2],11,25)
        else:assert t.fit.choose(rows,k)[0] in c.LIN
        locked+=rows
        c.put(c.local(7)/f'choices_s{k}.json',dict(study=s.run_id(),scope=k,rows=rows))
        keys=pd.MultiIndex.from_product([c.BOOST,range(1,49),range(1,4)],names=['arm','draw','inner']).to_frame(index=False)
        keys['scope']=k
        keys['from_pilot']=(k==1)&keys.draw.le(2)
        keys['checksum']=[f'unit-{k}-{i}' for i in range(len(keys))]
        c.table(7,f'inner_curves_s{k}',pd.concat([keys,pd.DataFrame(raw.reshape(-1,51),columns=[f'mae_{r}' for r in c.GRID])],axis=1))
    c.table(7,'outer_choices_locked',locked[:320])
    c.table(7,'inner_choices',locked)
    c.put(c.out(7)/'design.json',dict(run=s.run_id(),slots=528768,
          frozen={k:c.hashfile(c.local(7)/f'choices_s{k}.json') for k in c.SCOPES}))
    rows=t.choices()
    ids=[q for k in c.SCOPES for q in t.verify_selection(k,rows)]
    assert len(set(ids))==10368
    jobs,selected=t.refits(rows)
    assert len(set(jobs))==len(jobs)>=60 and all(k in c.OUTER for k,spec in jobs)
    assert selected==(c.BOOST[3],48,4800)
    # Deliberately change one winner. The independent recomputation must catch it.
    altered=[dict(x) for x in rows]
    altered[4]['draw']=1+altered[4]['draw']%48
    try:t.verify_selection(1,altered)
    except ValueError as err:assert 'minimum' in str(err)
    else:raise AssertionError('Altered selection accepted')
    d=c.sample()
    baseline=t.archived_linear(d)
    def simulate(base,spec,v):
        if spec[0] in c.LIN:return baseline[spec[0]][v]
        return baseline[c.LIN[0]][v]+(spec[1]+spec[2]/100)
    with patch.object(t.fit,'heldout',simulate):
        pred,trace=t.assemble(d,rows,jobs)
    assert len(trace)==20
    c.table(7,'oof',dict(source_row_id=d.x.index.to_numpy(),fold=d.fold,**pred),private=True)
    saved=t.aligned(d)
    for a in t.NAMES:np.testing.assert_array_equal(pred[a],saved[a])
    m,g,p=t.summaries(d,saved)
    assert (len(m),len(g),len(p))==(126,24,1260)
    w=p[p.fold!=0].groupby(['first','second']).first_minus_second_mae_rm.agg(
        min_gap_rm='min',max_gap_rm='max',folds_first_better=lambda z:(z<0).sum(),tied_folds=lambda z:(z==0).sum()).reset_index()
    assert len(w)==210
    print('PASS | synthetic score and prediction fixtures, 6 scopes, 384 choices and tamper detection. No model fitted.')

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='f0-offline-') as tmp:
        with patch.object(c,'PUBLIC',Path(tmp)/'summary'),patch.object(c,'PRIVATE',Path(tmp)/'private'):
            check_selection()
