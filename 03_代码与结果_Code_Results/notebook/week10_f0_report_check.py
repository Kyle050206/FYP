"""Reconcile the report with frozen development predictions. No fitting or holdout access.
Run from the project root using .venv-f0/bin/python -B notebook/week10_f0_report_check.py.
Only aggregate tables are written to results/week10_f0/v1/public/report_checks.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from week10_f0_study.common import sample
from week10_f0_study.diagnostics import labels

BASE = Path(__file__).resolve().parents[1] / 'results/week10_f0/v1'
PUBLIC = BASE / 'public/study_v1'
PVT = BASE / 'private/study_v1'
OUT = BASE / 'public/report_checks'


def read(p):
    return pd.read_csv(p, float_precision='round_trip')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(y, p, w, dec):
    err = p-y
    highest = dec == 10
    return dict(rows=len(p), mae_rm=abs(err).mean(), rmse_rm=np.sqrt(np.mean(err**2)),
                r2=1-np.sum(err**2)/np.sum((y-y.mean())**2), bias_rm=err.mean(),
                weighted_mae_rm=np.average(abs(err), weights=w),
                weighted_rmse_rm=np.sqrt(np.average(err**2, weights=w)),
                weighted_r2=1-w.dot(err**2)/w.dot((y-np.average(y, weights=w))**2),
                weighted_bias_rm=np.average(err, weights=w), d10_rows=highest.sum(),
                d10_mae_rm=abs(err[highest]).mean(), d10_bias_rm=err[highest].mean(),
                d10_severe_pct=100*np.mean(p[highest] <= .7*y[highest]))


def compare(a, b):
    for k in a.keys() & b.keys():
        np.testing.assert_allclose(a[k], b[k], atol=1e-8, rtol=0, err_msg=k)


def main():
    d = sample()
    y, w, dec = d.y, d.w, d.dec
    assert len(y) == 21940 and np.isfinite(w).all() and (w > 0).all()
    for i in (7, 8, 9):
        folder = PUBLIC / f'task{i}'
        meta = json.loads((folder / 'PASS.json').read_text())
        for filename, expected in meta['files'].items():
            assert digest(folder/filename) == expected, filename
    a, b = [read(PVT / f'task{i}/oof.csv') for i in (7, 8)]
    for df in (a, b):
        assert df.source_row_id.is_unique and np.array_equal(df.source_row_id, d.x.index)
        assert np.array_equal(df.fold, d.fold) and np.isfinite(df.to_numpy()).all()
    scores, cuts, tailchecks, pair_views = [], [], [], {}
    evidence = {}
    dev = read(BASE/'private/development_only.csv')
    evidence['sample'] = dict(rows=len(y),average_wage=y.mean(),
                              percentiles_25_50_75_90_99=np.quantile(y,[.25,.5,.75,.9,.99]).tolist(),
                              field_of_study_missing_pct=100*dev.Field_of_Study.isna().mean())
    hi = dec==10
    linear_diff = abs(a.Linear_log_L1.to_numpy()-y)-abs(a.Linear_log_L2.to_numpy()-y)
    evidence['linear_weight_gap'] = [
        dict(group=label,share=m.mean(),weighted_share=w[m].sum()/w.sum(),gap=linear_diff[m].mean(),
             weighted_gap=np.average(linear_diff[m], weights=w[m]),raw_ols_bias=(a.Linear_raw_L2.to_numpy()-y)[m].mean())
        for label,m in [('D1–9',~hi),('D10',hi)]]
    evidence['gap_composition_only'] = sum(g['weighted_share']*g['gap'] for g in evidence['linear_weight_gap'])
    pooled = read(PUBLIC/'task7/pooled_scores.csv')
    for row in pooled.to_dict('records'):
        p = a[row['model']].to_numpy()
        info = check(y, p, w, dec)
        compare(info, row)
        scores.append(dict(analysis='primary_and_controls', reference=row['model'], variant='oof', **info))
    assert len(scores) == 21 and pooled.model.is_unique
    for row in read(PUBLIC/'task7/fold_scores.csv').to_dict('records'):
        m = d.fold == row['fold']
        compare(check(y[m], a[row['model']].to_numpy()[m], w[m], dec[m]), row)
    refit = json.loads((PUBLIC/'task7/development_refit.json').read_text())
    assert refit['validation_score'] is None
    choices = read(PUBLIC/'task7/inner_choices.csv')
    larger = choices[(choices.scope>0)&(choices.plan=='primary')&(choices.draw>24)]
    smaller = choices[choices.plan=='draw24']
    changes = larger.merge(smaller,on=['scope','arm'],suffixes=['_48','_24'],validate='one_to_one')
    evidence['budget'] = dict(changed=len(changes),median_change=(changes.inner_mae_rm_24-changes.inner_mae_rm_48).median(),
                              hit_4800=int(((choices.scope>0)&(choices.plan=='primary')&(choices.rounds==4800)).sum()))
    for row in read(PUBLIC/'task7/joint_trace.csv').itertuples():
        m = d.fold == row.fold
        opt = choices[(choices.scope==row.fold)&(choices.plan==row.plan)&choices.joint]
        assert len(opt)==1 and (opt.iloc[0].arm,opt.iloc[0].draw,opt.iloc[0].rounds)==(row.arm,row.draw,row.rounds)
        # The 16 saved candidate columns use the primary budget only.
        main_arm = choices[(choices.scope==row.fold)&(choices.plan=='primary')&(choices.arm==row.arm)].iloc[0]
        if (row.draw,row.rounds)==(main_arm.draw,main_arm.rounds):
            np.testing.assert_array_equal(a.loc[m,'joint_'+row.plan], a.loc[m,row.arm])
    out = read(PUBLIC/'task8/pooled_sensitivity.csv')
    for row in out.to_dict('records'):
        ref, v = row['reference'], row['variant']
        if v in ('conditional','global'):
            series = b[ref+'_'+v]
        elif v == 'log_L1_direct':
            series = a[ref[:-2]+'L1']
        elif v == 'survey_training':
            series = b['survey_training__'+ref]
        elif v == 'grouped_refit':
            series = b['group_all_15__'+ref]
        else:
            assert v in ('original_oof_on_same_rows','equal_training','direct')
            series = a[ref]
        p = series.to_numpy()
        info = check(y, p, w, dec)
        compare(info, row)
        scores.append(dict(analysis=row['analysis'], reference=ref, variant=v, **info))
        if row['analysis'] == 'cross_fit_log_L2':
            for j in range(1,11):
                diff = (p-y)[dec==j]
                cuts.append(dict(reference=ref, variant=v, actual_decile=j, rows=len(diff),
                                 mae_rm=abs(diff).mean(), bias_rm=diff.mean(), rmse_rm=np.sqrt(np.mean(diff**2))))
    for view, ref in [('selected',refit['arm']), ('joint','joint_primary')]:
        p = a[ref].to_numpy()
        hi = dec == 10
        found = p > np.quantile(p, .9)
        severe = p <= .70*y
        close = abs(p-y) <= .10*y
        pairs = read(PVT/f'task9/pairs_{view}.csv')
        pair_views[view] = pairs
        u, v = pairs.case_pos.to_numpy(), pairs.control_pos.to_numpy()
        included = np.isin(np.arange(len(y)),u)
        unmatched = hi & severe & ~included
        evidence[view] = dict(matched=len(u),unmatched=int(unmatched.sum()),
                              matched_median=np.median(y[u]),unmatched_median=np.median(y[unmatched]),
                              severe_by_fold=[int((hi & severe & (d.fold==i)).sum()) for i in range(1,6)],
                              gap_by_fold=[float((p[u]-p[v])[pairs.fold.to_numpy()==i].mean()) for i in range(1,6)])
        assert np.unique(np.r_[u,v]).size == 2*len(u)
        assert (d.fold[u] == d.fold[v]).all() and (hi[u]&hi[v]&severe[u]&close[v]).all()
        assert (np.maximum(y[u],y[v]) <= 1.05*np.minimum(y[u],y[v])+1e-9).all()
        for label, idx in [('case',u),('control',v)]:
            np.testing.assert_array_equal(d.x.index[idx], pairs[label+'_source_row_id'])
            np.testing.assert_allclose(p[idx], pairs[label+'_forecast'], atol=1e-8, rtol=0)
        tails = read(PUBLIC/'task9/tail.csv')
        for name, mask in [('Actual D10',hi),('Predicted D10',found),('Missed D10',hi&~found)]:
            row = tails[(tails.view == view)&(tails.cohort == name)].iloc[0].to_dict()
            compare(dict(rows=mask.sum(), severe_n=(severe&mask).sum(),
                         mae_rm=abs(p[mask]-y[mask]).mean(), bias_rm=(p-y)[mask].mean()),row)
        matches = read(PUBLIC/'task9/pair_counts.csv')
        assert matches.loc[matches.view==view,'pairs'].sum() == len(pairs)
        mc = read(PUBLIC/'task9/matched_contributions.csv')
        mc = mc[mc.view==view]
        mean_gap = (p[u]-p[v]).mean()
        np.testing.assert_allclose((mc.case_minus_control_rm*mc.n_pairs).sum()/len(pairs),
                                   mean_gap, atol=1e-8, rtol=0)
        tailchecks.append(dict(view=view, reference=ref, pairs=len(pairs),
                               missed=int((hi&~found).sum()), severe=int((severe&hi).sum()),
                               missed_severe=int((hi&~found&severe).sum()),
                               prediction_gap_rm=mean_gap, actual_gap_rm=(y[u]-y[v]).mean(),
                               median_wage_gap_pct=pairs.gap_pct.median(), max_wage_gap_pct=pairs.gap_pct.max()))
    common = pair_views['selected'].merge(pair_views['joint'],on=['fold','case_pos','control_pos'],validate='one_to_one')
    evidence['same_pairs_by_fold'] = common.groupby('fold').size().tolist()
    cells = read(PUBLIC/'task9/industry_occupation.csv')
    largest = cells.loc[cells['view']=='selected'].nlargest(8,'rows')
    evidence['largest_eight'] = dict(n=int(largest.rows.sum()), severe=int(largest.severe_n.sum()))
    # Align the benchmark and selected specification on the published subgroup definitions.
    groups, matched = [], []
    lab = labels(d)
    baseline = abs(a.Linear_log_L1.to_numpy()-y)
    chosen = abs(a[refit['arm']].to_numpy()-y)
    subgroup = read(PUBLIC/'task9/subgroups.csv')
    for r in subgroup.to_dict('records'):
        if r['view'] != 'selected':
            continue
        m = lab[r['dimension']].eq(r['group']).to_numpy()
        assert m.sum() == r['rows'] and m.sum() >= 20
        compare(dict(mae_rm=chosen[m].mean()), r)
        joint = abs(a.joint_primary.to_numpy()[m]-y[m]).mean()
        same = subgroup[(subgroup['view']=='joint') & subgroup.dimension.eq(r['dimension']) & subgroup.group.eq(r['group'])]
        assert len(same)==1 and abs(joint-same.mae_rm.iloc[0])<1e-8
        groups.append(dict(dimension=r['dimension'], group=r['group'], rows=r['rows'],
                           linear_mae=baseline[m].mean(), selected_mae=chosen[m].mean(),
                           saving_rm=(baseline[m]-chosen[m]).mean(), bias_rm=r['bias_rm'],
                           saving_pct=100*(baseline[m]-chosen[m]).mean()/baseline[m].mean(), joint_mae=joint))
    # Every cell uses the same draw and number of trees across four objectives.
    grid = pd.concat(read(PUBLIC/f'task7/paired_grid_s{i}.csv') for i in range(1,6))
    assert not grid.duplicated(['scope','family','draw','rounds']).any()
    for family, g in grid.groupby('family'):
        diff = (g.raw_L2-g.log_L2)-(g.raw_L1-g.log_L1)
        assert len(g) == 5*48*51
        np.testing.assert_allclose(diff, g.difference_rm, rtol=0, atol=1e-8)
        matched.append(dict(family=family,cells=len(g),positive=int((diff>0).sum()),median_rm=diff.median()))
    OUT.mkdir(exist_ok=True)
    (OUT/'evidence.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False)+'\n')
    for name, rows in [('metrics',scores),('corrections_by_decile',cuts),('matched_audit',tailchecks),
                       ('group_comparison',groups),('aligned_settings',matched)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'), index=False)
    print('Checked', len(scores), 'pooled rows,', len(cuts), 'correction cells and both matched samples.')
    print(pd.DataFrame(tailchecks).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
