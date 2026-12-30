"""Test figure layouts from generated score fixtures only.
No training. Empty temporary outputs are removed when this process exits.
"""
from . import common as c, figures as figs, check_explain as explain_test, task9
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import tempfile

def review(tmp):
    with patch.object(c,'PUBLIC',tmp/'tables'),patch.object(c,'PRIVATE',tmp/'private'):
        d=c.sample()
        names,spec,pairs,base=explain_test.check_views(d)
        c.table(7,"pooled_scores",[dict(model=q,**c.scores(d,p)) for q,p in base.items()])
        summary=task9.reconcile(d,names,pairs)
        assert summary=={v:len(b) for v,b in pairs.items()}
        check=c.check
        panel=c.get(9,'feature_levels')
        check(panel[panel.feature.eq(c.EDU)].level.isin(['1','2','3','4']).all(),'Education plotting labels')
        rng=np.random.default_rng(87)
        scores=[];corr=[]
        for k in range(6):
            for f in figs.FAMILIES:
                scores.append(dict(fold=k,family=f,gain_L2_rm=rng.uniform(-2,115),gain_L1_rm=rng.uniform(-8,12)))
                if k==0:
                    for name in ['direct','global','conditional','log_L1_direct']:
                        corr.append(dict(analysis='cross_fit_log_L2',variant=name,reference=f+'_log_L2',
                                         mae_rm=rng.uniform(715,1040),bias_rm=rng.uniform(-236,75)))
        c.table(7,'scale_loss_contrasts',scores)
        c.table(8,'pooled_sensitivity',corr)
        # Build plausible display ranges to exercise labels that exceed four digits.
        for stem,field,scale in [('feature_contributions','mean_abs_rm',550),
                                 ('pair_interactions','mean_abs_rm',140),
                                 ('feature_levels','mean_rm',-370),
                                 ('matched_contributions','case_minus_control_rm',-1250)]:
            df=c.get(9,stem)
            df[field]=rng.uniform(-.25 if scale<0 else 0,1,len(df))*scale
            c.table(9,stem,df)
        names=figs.run()
        check(len(names)==7,'Missing figure')
        print('Layout fixture passed for',len(names),'figures.')
        return names

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='f0-layout-') as tmp:
        review(Path(tmp))
