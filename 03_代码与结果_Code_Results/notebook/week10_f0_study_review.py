"""Open or run this script in PyCharm to refresh the evidence notebook.
Read-only analysis of accepted tables and figures. No estimator or partition is fitted.
"""
from pathlib import Path
import os, sys, json, hashlib, base64, datetime, subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PY=ROOT/'.venv-f0/bin/python'
BOOK=HERE/'week10_f0_study_review.ipynb'
PUBLIC=ROOT/'results/week10_f0/v1/public'
FOLDER=PUBLIC/'study_v1'
INDEX=FOLDER/'review_manifest.json'

def filehash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def create():
    import nbformat as nb
    cells=[]
    def section(txt):cells.append(nb.v4.new_markdown_cell(txt.strip()))
    def code(txt):cells.append(nb.v4.new_code_cell(txt.strip()))
    section("""
# Wage prediction with nine survey inputs
**Development study · Tasks 7–9**

How much does a change in wage scale help under squared and absolute loss? How much does the choice of model matter? The first comparison holds the nine predictors and the validation folds fixed. The next two sections examine the errors and explain the forecasts on held-out development rows.

Run the cells in order to read locally verified outputs. A section becomes available once its acceptance file and source checksums agree. This notebook loads aggregate files only. The separate training entry point is `run_f0_study.py`.
""")
    code("""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
from IPython.display import display, Image

root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'notebook/week10_f0/protocol_config.json').is_file())
pub = root/'results/week10_f0/v1/public'
folder = pub/'study_v1'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def task(n):
    return folder/f'task{n}'

def frame(n, name):
    assert n in passed and name+'.csv' in passed[n]['files']
    return pd.read_csv(task(n)/(name+'.csv'), float_precision='round_trip')

def show(df, columns=None, digits=2):
    z = df if columns is None else df.loc[:, columns.split()]
    with pd.option_context('display.max_rows', 65, 'display.max_columns', 14, 'display.max_colwidth', 64):
        display(z.round(digits).reset_index(drop=True))

def figure(name):
    if 9 in passed and name in passed[9]['figures']:
        path = task(9)/(name+'.png')
        assert sha(path) == passed[9]['files'][path.name]
        display(Image(data=path.read_bytes(), format='png', width=845))

passed = {}
for n in (7, 8, 9):
    path = task(n)/'PASS.json'
    if not path.is_file():
        break
    info = read_json(path)
    assert info['stage'] == n and not info['test_scored']
    for filename, expected in info['files'].items():
        assert Path(filename).name == filename and sha(task(n)/filename) == expected, filename
    if n == 8:
        assert info['parent'] == sha(task(7)/'PASS.json')
    if n == 9:
        assert all(info[f'task{k}'] == sha(task(k)/'PASS.json') for k in (7, 8))
    passed[n] = info
print('Accepted development results')
for n in (7, 8, 9):
    print('Task', n, passed[n]['finished'] if n in passed else 'pending')
""")
    section("""
### Engineering check before the search

One 4,800-round fit supplies forecasts at 51 checkpoints. A direct fit ending at each requested round checks whether this shortcut changed a forecast. The pilot covers the first two draws on the three inner splits of outer fold 1.
""")
    code("""
pilot = pub/'pilot_v1'
evidence = read_json(pilot/'review_manifest.json')['source_evidence']
for item in ['approval_all.json', 'direct_audit.csv', 'feature_audit.csv']:
    assert sha(pilot/item) == evidence[str((pilot/item).relative_to(root))]
a = read_json(pilot/'approval_all.json')
assert a['main_curves'] == 72 and a['cold_fits'] == a['checkpoints'] == 3672
assert a['all_72_reloaded'] and a['skipped'] == 2 and a['duplicate_stages'] == a['duplicate_summary'] == 0
assert max(a['cold_gap_rm'], a['cold_mae_gap_rm']) < 1e-8
print(f"All {a['cold_fits']:,} independent checks passed. Maximum prediction gap {a['cold_gap_rm']:.3e} RM.")
audit = pd.read_csv(pilot/'feature_audit.csv')
show(audit, 'family inner n_train n_valid encoding width ordered_education unseen_nominal_cells')
""")
    section("""
## 7. Comparing complete prediction pipelines

Each of four families has a raw and log specification under each loss. Within a tree family the four specifications share 48 candidate settings. Each specification chooses a single setting and checkpoint by the lowest arithmetic mean of three inner MAEs in RM. Log forecasts are exponentiated before scoring. The training median is a separate reference.

The first table pools one outer-fold prediction per employee. Positive bias means overprediction. The second table shows the joint decision made *inside* each of the five outer training sets. The all-development choice is selected separately and has no performance score of its own here.
""")
    code("""
if 7 in passed:
    assert passed[7]['curves'] == 10368 and passed[7]['checkpoints'] == 528768
    scores = frame(7, 'pooled_scores')
    joint = frame(7, 'joint_selections')
    families = scores[~scores.model.str.startswith('joint_')]
    assert len(families) == 17 and scores.rows.eq(21940).all()
    show(families, 'model mae_rm rmse_rm r2 bias_rm weighted_mae_rm d10_mae_rm d10_severe_pct', 3)
    show(joint[(joint.plan == 'primary') & (joint.scope > 0)], 'scope arm draw rounds inner_mae_rm at_lower at_upper')
    choice = read_json(task(7)/'development_refit.json')
    assert choice['validation_score'] is None and choice['arm'] == passed[7]['refit_arm']
    print('All-development selection', choice['arm'], 'draw', choice['draw'], 'rounds', choice['rounds'])
    display(pd.DataFrame([choice['params']]).T.rename(columns={0:'Value'}))
""")
    section("""
### Scale and loss

For each family the log gain is raw MAE minus log MAE. A positive difference between the two gains means that logs helped more under squared loss. Separately, the matched comparison uses the same draw and round in all four inner scores. Its repeated settings and folds share training records.
""")
    code("""
if 7 in passed:
    gains = frame(7, 'scale_loss_contrasts')
    show(gains[gains.fold == 0], 'family raw_L2 log_L2 gain_L2_rm raw_L1 log_L1 gain_L1_rm difference_rm')
    fold_gains = gains[gains.fold > 0].pivot(index='family', columns='fold', values='difference_rm')
    display(fold_gains.round(2))
    paired = pd.concat([frame(7, f'paired_grid_s{k}').assign(scope=k) for k in range(1, 6)], ignore_index=True)
    assert len(paired) == 5*3*48*51 and not paired.duplicated(['scope','family','draw','rounds']).any()
    display(paired.groupby('family').agg(settings=('difference_rm','size'), mean_L2_gain=('gain_L2_rm','mean'),
            mean_L1_gain=('gain_L1_rm','mean'), positive_share=('difference_rm',lambda x:(x>0).mean())).round(3))
    figure('scale_by_loss')
""")
    section("""
### Sensitivity to the search budget

The joint procedure chooses among all 16 alternatives using inner folds. Its restricted variants use either the first 24 draws or a lower round cap, changing one limit at a time. Each changed choice is refitted on the corresponding outer training set. The boundary counts include the five outer decisions per tree specification.
""")
    code("""
if 7 in passed:
    show(scores[scores.model.str.startswith('joint_')], 'model mae_rm rmse_rm bias_rm weighted_mae_rm d10_mae_rm')
    picks = frame(7,'inner_choices')
    tree_picks = picks[(picks.scope>0) & (picks.plan=='primary') & (picks.draw>0)]
    assert len(tree_picks)==60
    display(tree_picks.groupby('arm').agg(first_checkpoint=('at_lower','sum'), last_checkpoint=('at_upper','sum'),
                                          minimum_round=('rounds','min'), maximum_round=('rounds','max')))
    print('Changed selections out of five outer folds')
    display(frame(7,'joint_trace').groupby('plan').same_as_primary.apply(lambda s:int((~s).sum())))
""")
    section("""
## 8. Sensitivity checks

### Retransformation

For each log squared-loss model the outer forecast stays fixed. The factors use cross-fitted predictions within that outer training portion. The global factor averages the observed-to-predicted wage ratio. Conditional factors average it in five groups of predicted log wages. Compare changes in individual MAE and in signed average error. Log absolute loss is a separate fit.
""")
    code("""
if 8 in passed:
    sens = frame(8,'pooled_sensitivity')
    assert len(sens)==22
    show(sens[sens.analysis=='cross_fit_log_L2'], 'reference variant mae_rm bias_rm rmse_rm r2 d10_mae_rm')
    print('Largest selected inner-score replay gap (RM)', passed[8]['maximum_replay_mae_gap_rm'])
    figure('correction_tradeoff')
""")
    section("""
### Survey weights and repeated records

The survey fit retains each fold’s original joint choice and rescales the training weights to mean one. Evaluation uses both equal and survey weights. The state decomposition first changes state shares and then changes weights within each state.

The grouping check keeps all observations and assigns complete matches across the 15 recorded fields to one fold. This changes training composition and uses recorded pay to define matches. It is a retrospective sensitivity check with fixed settings. Matching alone does not establish identity.
""")
    code("""
if 8 in passed:
    show(sens[sens.analysis=='survey_training'], 'variant mae_rm weighted_mae_rm bias_rm weighted_bias_rm d10_mae_rm')
    show(frame(8,'weight_decomposition'))
    show(frame(8,'group_coverage'), 'key repeated_groups rows_in_groups excess largest cross_rows cross_rows_after')
    show(sens[sens.analysis=='group_all_15'], 'reference variant mae_rm delta_mae_rm rmse_rm d10_mae_rm')
    show(frame(8,'duplicate_slices'))
""")
    section("""
## 9. Where the forecasts miss

The selected view uses the five outer models of the specification chosen on all development data. The joint view follows the inner choice in each fold. Actual deciles describe errors among people with similar observed pay. Predicted deciles ask how the forecasts behave among people given similar estimates. Ties stay together.
""")
    code("""
if 9 in passed:
    print(passed[9]['models'])
    show(frame(9,'sources'), 'view fold arm draw rounds')
    bins = frame(9,'deciles')
    show(bins[bins['view']=='selected'], 'basis decile rows mae_rm bias_rm actual_at_or_below_pct severe_pct')
    figure('deciles_selected')
    figure('deciles_joint')
    show(frame(9,'tail'), 'view cohort rows mae_rm bias_rm severe_n severe_d10_share_pct squared_share_pct')
""")
    section("""
### Subgroups and high-wage pairs

The subgroup tables cover six dimensions. The public tables display groups of at least 20 people. Each high-wage match pairs a forecast of at most 70% of actual pay with one within 10%, inside the same fold. Both wages belong to actual D10. The larger wage is at most 1.05 times the smaller. Pairing uses each observation at most once.
""")
    code("""
if 9 in passed:
    groups = frame(9,'subgroups')
    show(groups[groups['view']=='selected'], 'dimension group rows mae_rm bias_rm weighted_mae_rm severe_pct')
    show(frame(9,'pair_counts'), 'view fold high_n severe_n close_n pairs unmatched_severe median_gap_pct')
    cells = frame(9,'industry_occupation')
    show(cells[cells['view']=='selected'], 'industry occupation rows severe_n severe_pct matched_severe_n matched_close_n')
""")
    section("""
### Explaining predictions in RM

The panel has 12 observations from each actual wage decile in each outer fold. Each of the 512 subsets uses 20 reference rows from the corresponding training fold. For log models, exponentiation precedes averaging over the references. All nine contributions plus the fold reference must recover the stored forecast.

The feature ranking uses the balanced 600-person panel. The matched differences use a separate set of pairs. Contributions describe the fitted model and depend on the reference distribution. Pair interactions are the full index for each unordered pair.
""")
    code("""
if 9 in passed:
    source = frame(9,'explanation_audit')
    assert source.max_reconstruction_gap_rm.max()<1e-8 and source.fold_reload_gap_rm.max()<1e-8
    print('Largest reconstruction gap (RM)', source.max_reconstruction_gap_rm.max())
    show(source, 'view fold arm sample_n train_reference_n subsets baseline_rm')
    show(frame(9,'feature_contributions'), 'view arm feature sample_n mean_abs_rm mean_rm positive_pct')
    show(frame(9,'matched_contributions'), 'view arm n_pairs feature case_minus_control_rm mean_prediction_gap_rm')
    for name in ('shapley_effects','shapley_direction','matched_contributions'):
        figure(name)
""")
    section("""
### Source trail

The original specification is in the week10_f0 directory. The study package contains search.py, models.py, task7.py, task8.py, diagnostics.py, explain.py, figures.py and task9.py. The tables and original figures sit under results/week10_f0/v1/public/study_v1. Inner curves, the recorded choices and the model index allow each comparison to be traced back to its fold. The reserved partition remains outside this notebook.
""")
    doc=nb.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
    for i,cell in enumerate(doc.cells):cell.id=f'f0-review-{i:02d}'
    return doc

def run():
    if Path(sys.prefix).resolve()!=(ROOT/'.venv-f0').resolve():
        subprocess.run([str(PY),'-B',str(Path(__file__).resolve())],cwd=ROOT,check=True)
        return
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        os.environ[name]='1'
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(ROOT/'.venv-f0/mpl'),PYTHONDONTWRITEBYTECODE='1')
    import nbformat as nb
    from jupyter_client import KernelManager
    from nbclient import NotebookClient
    from week10_f0.data import write,dump
    doc=create()
    old=nb.read(BOOK,as_version=4) if BOOK.exists() else None
    if old and [c.source for c in old.cells]!=[c.source for c in doc.cells]:
        if not INDEX.exists() or filehash(BOOK)!=json.loads(INDEX.read_text()).get('notebook'):
            raise RuntimeError('Local edits detected. Preserve the edited notebook before rebuilding.')
    for c in doc.cells:
        if c.cell_type=='code':compile(c.source,'<review>','exec')
    accepted={n:filehash(FOLDER/f'task{n}'/'PASS.json') for n in [7,8,9] if (FOLDER/f'task{n}'/'PASS.json').is_file()}
    km=KernelManager(kernel_name='python3',transport='ipc',ip=f'/tmp/fyp79-{os.getpid()}')
    km.kernel_spec.argv[0]=sys.executable
    NotebookClient(doc,km=km,timeout=180,allow_errors=False,resources={'metadata':{'path':str(HERE)}}).execute(cleanup_kc=True)
    nb.validate(doc)
    expected=[]
    if 9 in accepted:
        proof=json.loads((FOLDER/'task9'/'PASS.json').read_text())
        expected=[filehash(FOLDER/'task9'/(name+'.png')) for name in proof['figures']]
    rendered=[hashlib.sha256(base64.b64decode(o['data']['image/png'])).hexdigest()
              for cell in doc.cells if cell.cell_type=='code' for o in cell.outputs if 'image/png' in o.get('data',{})]
    if sorted(expected)!=sorted(rendered):raise RuntimeError('Embedded figure differs from local PNG')
    if [n for n in [7,8,9] if (FOLDER/f'task{n}'/'PASS.json').is_file()]!=list(accepted):
        raise RuntimeError('A stage completed during refresh. Run again.')
    write(BOOK,nb.writes(doc)+'\n')
    dump(INDEX,dict(refreshed=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                    notebook=filehash(BOOK),generator=filehash(Path(__file__)),accepted=accepted,
                    images=rendered,reads_holdout=False))
    print('Verified notebook',BOOK.name,'accepted',list(accepted),'embedded original figures',len(rendered))

if __name__=='__main__':run()
