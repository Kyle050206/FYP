"""Task 9 error diagnostics on frozen OOF predictions. No access to the refit model."""
from .common import *
from . import models as fit, task7 as t7
from scipy.optimize import linear_sum_assignment

# Labels follow the Week 9 error tables. Industry and occupation were already
# mapped by the audited crosswalk when building the development-only frame.
STATES = dict(
    enumerate(
        (
            "Johor",
            "Kedah",
            "Kelantan",
            "Melaka",
            "Negeri Sembilan",
            "Pahang",
            "Pulau Pinang",
            "Perak",
            "Perlis",
            "Selangor",
            "Terengganu",
            "Sabah",
            "Sarawak",
            "Kuala Lumpur",
            "Labuan",
            "Putrajaya",
        ),
        start=1,
    )
)
MSIC = {
    "A": "Agriculture, forestry and fishing",
    "B": "Mining and quarrying",
    "C": "Manufacturing",
    "D": "Electricity and gas supply",
    "E": "Water, sewerage and waste management",
    "F": "Construction",
    "G": "Wholesale and retail trade, vehicle repair",
    "H": "Transportation and storage",
    "I": "Accommodation and food services",
    "J": "Information and communication",
    "K": "Finance and insurance",
    "L": "Real estate",
    "M": "Professional, scientific and technical",
    "N": "Administrative and support services",
    "O": "Public administration and defence",
    "P": "Education",
    "Q": "Health and social work",
    "R": "Arts, entertainment and recreation",
    "S": "Other services",
    "T": "Households as employers",
    "U": "Extraterritorial organisations",
}


DIM = ["State", "Residence", "Sex", "Ethnic group", "Industry", "Occupation"]


def labels(d):
    out = pd.DataFrame(
        {
            "State": d.x.State.map(STATES),
            "Residence": d.x.Strata.map({1: "Urban", 2: "Rural"}),
            "Sex": d.x.Sex.map({1: "Male", 2: "Female"}),
            "Ethnic group": d.x.Ethnic_Group.map(
                {1: "Bumiputera", 2: "Chinese", 3: "Indian", 4: "Other ethnic groups"}
            ),
            "Industry": d.x.Industry_Section.map(
                {c: c + " · " + label for c, label in MSIC.items()}
            ),
            "Occupation": d.x.Occupation_Group,
        }
    )
    check(not out.isna().any().any(), "Unlabelled groups")
    return out.reset_index()


JOINT=t7.JOINT['primary']
KINDS=('selected','joint')

def targets(rows):
    fixed=fit.choose(rows,0)[0]
    models={'selected':fixed,'joint':JOINT}
    choices={'selected':{k:fit.choose(rows,k,arm=fixed) for k in OUTER},
             'joint':{k:fit.choose(rows,k) for k in OUTER}}
    return models,choices

def detail(d,p):
    check(p.shape==d.y.shape and np.isfinite(p).all(),'Invalid OOF input')
    t=labels(d)
    check(np.array_equal(t.source_row_id,d.x.index),'Label row mismatch')
    t['pos']=np.arange(len(t))
    t['fold']=d.fold
    t['actual']=d.y
    t['forecast']=p
    t['weight']=d.w
    t['decile']=d.dec
    # Ties at a cut remain together in the lower interval, as with the recorded actual deciles.
    cuts=np.quantile(p,np.linspace(0,1,11)[1:-1])
    t['predicted_decile']=1+np.searchsorted(cuts,p,side='left')
    check(t.groupby('forecast').predicted_decile.nunique().max()==1,'Split prediction ties')
    if len(np.unique(cuts))==9:
        np.testing.assert_array_equal(t.predicted_decile,pd.qcut(p,10,labels=False)+1)
    # Fixed count for the top 1%. Include an alternative with all ties at the boundary.
    order=np.lexsort((d.x.index.to_numpy(),-d.y))
    n=int(np.ceil(len(d.y)*.01))
    t['top1']=False
    t.loc[order[:n],'top1']=True
    t['top1_including_ties']=d.y>=d.y[order[n-1]]
    t['e']=p-d.y
    t['ae']=abs(t.e)
    t['severe']=p<=.70*d.y
    t['close']=abs(p-d.y)<=.10*d.y
    t['relative']=t.e/d.y
    check(not (t.severe & t.close).any(),'Overlapping case definitions')
    return t

def pct(num,den):
    return float(100*num/den) if den else np.nan

def describe(g):
    if not len(g):return dict(rows=0,severe_n=0,close_n=0)
    return dict(rows=len(g),actual_mean_rm=g.actual.mean(),prediction_mean_rm=g.forecast.mean(),
                actual_median_rm=g.actual.median(),forecast_median_rm=g.forecast.median(),
                mae_rm=g.ae.mean(),rmse_rm=np.sqrt((g.e**2).mean()),bias_rm=g.e.mean(),
                weighted_mae_rm=np.average(g.ae,weights=g.weight),
                weighted_rmse_rm=np.sqrt(np.average(g.e**2,weights=g.weight)),
                weighted_bias_rm=np.average(g.e,weights=g.weight),
                median_relative_error_pct=100*g.relative.median(),mean_absolute_relative_pct=100*abs(g.relative).mean(),
                actual_at_or_below_pct=100*g.e.ge(0).mean(),actual_strictly_below_pct=100*g.e.gt(0).mean(),
                close_n=int(g.close.sum()),within_10_pct=100*g.close.mean(),
                severe_n=int(g.severe.sum()),severe_pct=100*g.severe.mean(),
                weighted_severe_pct=100*np.average(g.severe,weights=g.weight))

def summarize(t,dim):
    result=[]
    for name,g in t.groupby(dim,observed=True,sort=True):
        result.append(dict(dimension=dim,group=name,share_pct=pct(len(g),len(t)),
                      weighted_share_pct=pct(g.weight.sum(),t.weight.sum()),**describe(g)))
    z=pd.DataFrame(result)
    check(z.rows.sum()==len(t) and z.severe_n.sum()==t.severe.sum(),'Group counts')
    check(abs(np.average(z.mae_rm,weights=z.rows)-t.ae.mean())<TOL,'Group MAE')
    check(abs(np.average(z.weighted_mae_rm,weights=z.weighted_share_pct)-np.average(t.ae,weights=t.weight))<TOL,'Group weighted MAE')
    return z

def wage_bins(t):
    records=[];boundaries=[]
    for label,key,var in [('actual','decile','actual'),('predicted','predicted_decile','forecast')]:
        scores_by_group=summarize(t,key).set_index('group')
        for dec in range(1,11):
            g=t[t[key]==dec]
            stats=scores_by_group.loc[dec].to_dict() if len(g) else describe(g)
            stats.pop('dimension',None)
            records.append(dict(basis=label,decile=dec,min_rm=g[var].min(),max_rm=g[var].max(),**stats))
        for j,cut in enumerate(np.quantile(t[var],np.linspace(0,1,11)[1:-1]),1):
            eq=t[var].eq(cut)
            boundaries.append(dict(basis=label,after_decile=j,cut_rm=cut,at_cut=int(eq.sum()),
                              lower_side=int((t[key]<=j).sum()),upper_side=int((t[key]>j).sum()),
                              ties_in_lower=int((eq & (t[key]<=j)).sum()),ties_in_upper=int((eq & (t[key]>j)).sum())))
    return pd.DataFrame(records),pd.DataFrame(boundaries)

def match(t):
    """Week 9 matching rule, recomputed from this pipeline's direct OOF forecasts."""
    results=[];tally=[]
    high=t[t.decile.eq(10)].sort_values('source_row_id')
    for k in OUTER:
        block=high[high.fold.eq(k)]
        bad=block[block.severe]
        close=block[block.close]
        # An extra disallowed edge costs more than all permissible gaps combined.
        u=bad.actual.to_numpy()[:,None]
        v=close.actual.to_numpy()[None,:]
        gap=abs(np.log(u)-np.log(v))
        eligible=np.maximum(u,v)*100<=105*np.minimum(u,v)
        i,j=linear_sum_assignment(np.where(eligible,gap,len(block)+1.))
        ok=eligible[i,j]
        i,j=i[ok],j[ok]
        selected=pd.DataFrame(dict(fold=k,case_pos=bad.pos.to_numpy()[i],control_pos=close.pos.to_numpy()[j],
                                   gap_pct=np.expm1(gap[i,j])*100))
        results.append(selected)
        tally.append(dict(fold=k,high_n=len(block),severe_n=len(bad),close_n=len(close),pairs=len(i),
                          unmatched_severe=len(bad)-len(i),unmatched_close=len(close)-len(j),
                          median_gap_pct=selected.gap_pct.median(),max_gap_pct=selected.gap_pct.max()))
    pairs=pd.concat(results,ignore_index=True)
    pos=pairs[['case_pos','control_pos']].to_numpy().ravel()
    check(len(np.unique(pos))==2*len(pairs) and pairs.gap_pct.le(5+TOL).all(),'Match reuse or gap')
    for side,key in [('case','severe'),('control','close')]:
        part=t.loc[pairs[side+'_pos']]
        check(part[key].all() and part.decile.eq(10).all() and np.array_equal(part.fold,pairs.fold),'Matching error')
        for field in ('source_row_id','forecast','actual','Industry','Occupation'):
            pairs[side+'_'+field]=part[field].to_numpy()
    return pairs,pd.DataFrame(tally)

def tail(t):
    hi=t.decile.eq(10)
    found=t.predicted_decile.eq(10)
    bad=hi&t.severe
    total_sq=(t.e**2).sum()
    groups=[('All',t.pos.ge(0)),('Actual D10',hi),('Predicted D10',found),('Both D10',hi&found),
            ('Missed D10',hi&~found),('Predicted D10 only',~hi&found),('Top 1%',t.top1),
            ('Top 1% including boundary ties',t.top1_including_ties),('Other 99%',~t.top1)]
    summary=[]
    for label,mask in groups:
        g=t.loc[mask]
        summary.append(dict(cohort=label,**describe(g),squared_share_pct=pct((g.e**2).sum(),total_sq),
                       abs_share_pct=pct(g.ae.sum(),t.ae.sum()),severe_d10_share_pct=pct((mask&bad).sum(),bad.sum()),
                       actual_d10_n=(mask&hi).sum(),predicted_d10_n=(mask&found).sum()))
    conf=pd.crosstab(t.decile,t.predicted_decile).reindex(index=range(1,11),columns=range(1,11),fill_value=0)
    check(conf.to_numpy().sum()==len(t) and conf.loc[10,10]==(hi&found).sum(),'Cross classification')
    return pd.DataFrame(summary),conf.add_prefix('predicted_').reset_index()

def cells(t,pairs):
    high=t[t.decile.eq(10)].copy()
    for side in ('case','control'):high['matched_'+side]=high.pos.isin(pairs[side+'_pos'])
    out=[]
    for (i,o),g in high.groupby(['Industry','Occupation'],observed=True):
        out.append(dict(industry=i,occupation=o,**describe(g),share_of_severe_pct=pct(g.severe.sum(),high.severe.sum()),
                   matched_severe_n=int(g.matched_case.sum()),matched_close_n=int(g.matched_control.sum()),
                   matched_count_difference=int(g.matched_case.sum()-g.matched_control.sum())))
    df=pd.DataFrame(out).sort_values(['severe_n','rows','industry','occupation'],ascending=[False,False,True,True])
    check(df.rows.sum()==len(high) and df.severe_n.sum()==high.severe.sum() and
          df.matched_severe_n.sum()==df.matched_close_n.sum()==len(pairs),'Cell totals')
    return df

def analyse(d,rows,base):
    names,choices=targets(rows)
    pairs={};blocks={}
    for kind in KINDS:
        arm=names[kind]
        t=detail(d,base[arm])
        pairs[kind],counts=match(t)
        table(9,'pairs_'+kind,pairs[kind],private=True)
        by_group=pd.concat([summarize(t,dim) for dim in DIM],ignore_index=True)
        by_decile,bounds=wage_bins(t)
        cohorts,conf=tail(t)
        intersections=cells(t,pairs[kind])
        allstats=scores(d,base[arm])
        for col in ['mae_rm','bias_rm','rmse_rm','weighted_mae_rm','weighted_bias_rm']:
            check(abs(cohorts.iloc[0][col]-allstats[col])<TOL,'Mismatch with Task 7')
        check(abs(cohorts.iloc[1].mae_rm-allstats['d10_mae_rm'])<TOL,'D10 mismatch')
        trace=pd.DataFrame([dict(fold=k,arm=s[0],draw=s[1],rounds=s[2],model_id=fit.stem(k,s))
                            for k,s in choices[kind].items()])
        frames={'deciles':by_decile,'decile_cuts':bounds,'actual_by_predicted':conf,'tail':cohorts,
                'subgroups':by_group,'pair_counts':counts,'industry_occupation':intersections,'sources':trace}
        for key,frame in frames.items():
            blocks.setdefault(key,[]).append(frame.assign(view=kind,reference=arm))
    for key,items in blocks.items():
        full=pd.concat(items,ignore_index=True)
        if key in ('subgroups','industry_occupation'):
            table(9,key+'_all',full,private=True)
            full=full[full.rows.ge(20)]
        table(9,key,full)
    return names,choices,pairs
