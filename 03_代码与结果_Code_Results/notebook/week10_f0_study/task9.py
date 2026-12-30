"""Task 9. Explain and diagnose only frozen, aligned development predictions."""
from .common import *
from . import task7 as t7, task8 as t8, diagnostics, explain, figures, models

def dependencies():
    earlier=verified(7)
    alt=verified(8)
    check(alt['parent']==hashfile(out(7)/'PASS.json'),'Task 8 was run against different predictions')
    check(alt['code']==hashfile(Path(t8.__file__)) and earlier['code']==hashfile(Path(t7.__file__)),
          'Unverified analysis source')
    check(earlier['model_code']==models.version() and alt['development_arm']==earlier['refit_arm'],'Wrong model version')
    return earlier['refit_arm']

def validate_inputs(d,rows,base):
    names,choices=diagnostics.targets(rows)
    reg=get(7,'model_index').set_index('model_id',verify_integrity=True)
    for view,arm in names.items():
        for k in OUTER:
            s=choices[view][k]
            label=models.stem(k,s)
            record=reg.loc[label]
            check(record.fold==k and record.role=='outer' and record.arm==s[0] and record.draw==s[1] and
                  record.rounds==s[2],'Outer prediction source')
            folder=models.folder(k,s)
            _,v=parts(d,k)
            z=models.heldout(folder,s,v)
            np.testing.assert_allclose(z,base[arm][v],atol=TOL,rtol=0)
            info=meta(folder/'model_record.json')
            check(record.model_sha256==info['files'][info['filename']] and
                  record.encoder_sha256==info['files']['encoder.json'],'Mismatch in outer model or encoder')
    return names

def reconcile(d,names,pairs):
    pooled=get(7,'pooled_scores').set_index('model',verify_integrity=True)
    stats=get(9,'tail').set_index(['view','cohort'],verify_integrity=True)
    group=get(9,'subgroups_all',True)
    wage=get(9,'deciles')
    tally=get(9,'pair_counts')
    sources=get(9,'sources').merge(get(9,'explanation_audit'),on=['view','fold','arm','model_id'],validate='one_to_one')
    check(len(sources)==10 and sources.sample_n.sum()==1200 and sources.train_reference_n.eq(20).all(),'Missing explanation provenance')
    for view,arm in names.items():
        g=group.loc[group['view']==view]
        check(set(g.dimension)==set(diagnostics.DIM) and g.groupby('dimension').rows.sum().eq(len(d.y)).all(),'Population totals')
        w=wage[wage['view']==view]
        check(len(w)==20 and w.groupby('basis').rows.sum().eq(len(d.y)).all(),'Decile totals')
        m=pooled.loc[arm]
        overall=stats.loc[(view,'All')]
        top=stats.loc[(view,'Actual D10')]
        found=stats.loc[(view,'Both D10')]
        missed=stats.loc[(view,'Missed D10')]
        for field in ('mae_rm','rmse_rm','bias_rm','weighted_mae_rm','weighted_bias_rm'):
            check(abs(m[field]-overall[field])<TOL,'Pooled error mismatch')
        check(top.rows==m.d10_rows==found.rows+missed.rows and top.severe_n==found.severe_n+missed.severe_n,
              'D10 coverage')
        for field in ('mae_rm','bias_rm','severe_pct'):
            check(abs(top[field]-m['d10_'+field])<TOL,'D10 mismatch')
        counts=tally[tally['view']==view]
        check(len(counts)==5 and counts.pairs.sum()==len(pairs[view]) and counts.severe_n.sum()==top.severe_n,
              'Matching totals')
    return {key:len(z) for key,z in pairs.items()}

def run(workers):
    guard()
    approved=dependencies()
    state(9,'alignment')
    d=sample()
    rows=t7.choices()
    base=t7.aligned(d)
    expected=validate_inputs(d,rows,base)
    check(approved==expected['selected'],'Development-arm mismatch')
    state(9,'diagnostics')
    names,choices,pairs=diagnostics.analyse(d,rows,base)
    check(names==expected,'Target mismatch')
    guard()
    files,info=explain.run(d,base,names,choices,pairs,workers)
    matches=reconcile(d,names,pairs)
    state(9,'rendering')
    images=figures.run()
    check(len(images)==6+int(matches['selected']>=20),'Figure coverage')
    artefacts=files+[local(9)/(name+'.csv') for name in ['pairs_selected','pairs_joint','subgroups_all',
                          'industry_occupation_all','feature_levels_all','matched_contributions_all','panel','pair_gaps']]
    check(len(artefacts)==len(set(artefacts)) and all(p.stat().st_size>0 for p in artefacts),'Missing private audit files')
    code={f:hashfile(SRC/f) for f in ['task9.py','diagnostics.py','explain.py','figures.py']}
    put(out(9)/'interpretation.json',dict(
        views={'selected':'Outer fits for the arm chosen by all-development inner validation, with fold-specific inner tuning.',
               'joint':'Outer fits of the full selection procedure. Contributions by arm remain separate.'},
        population='Development only. No prediction from the all-development refit enters the diagnostics.',
        error='Prediction minus recorded wage in RM per month.',
        groups='The public subgroup, high-wage cell and feature-level tables show groups with at least 20 observations.',
        matching='Actual D10 within outer fold. Compare forecasts at most 70% of observed wages to forecasts within 10%. The larger wage is at most 1.05 times the smaller. The assignment maximises pair count then minimises total absolute log-wage gap.',
        historical='The previous 374 pairs were based on a historical corrected model. The current matched samples are rebuilt independently.',
        panel='Each fold contributes 12 observations per actual-wage decile. Additional matched individuals are used only for pair analyses. Panel summaries weight each panel member equally.',
        game='Each of 512 coalitions keeps the selected inputs and takes other fields jointly from each of 20 training references. The mean uses RM predictions after any exponentiation. Hybrid combinations can be sparse.',
        interactions='Full Shapley interaction index for each of 36 unordered pairs. These are reported separately from the additive attribution sum.',
        figures=images))
    guard()
    seal(9,dict(task7=hashfile(out(7)/'PASS.json'),task8=hashfile(out(8)/'PASS.json'),code=code,
                models=names,rows=len(d.y),matched_pairs=matches,figures=images,**info),artefacts)
