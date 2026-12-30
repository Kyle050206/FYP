# Week 10 | Choosing a salary predictor on development data

SIT3025 · Statistical Science · 2022 salary and wage survey

Open `notebook/week10_unified_selection.ipynb` for the study and its saved results. It reads summary files by default, so the public notebook works without the survey. All new results are under `results/week10/unified_selection/v1/`. The separate Week 10 education and linear studies describe how the inputs and benchmarks were chosen.

## Research question

How accurately can we predict monthly G8 pay in RM when a worker's characteristics, job, industry and highest certificate are known? We minimise the average absolute error per surveyed record. Survey-weighted measures address a different target and are shown alongside. Observed salary, G14 and the survey weight never enter the predictor matrix.

There are 21,940 development records. The original external partition is outside this run. Development data informed earlier modelling decisions, so the results describe an internal comparison. The original 5,485 records have a history of exploratory use in earlier weeks and must not be presented as a previously unseen sample.

## What was held constant

* The same ten predictors and original five outer folds apply throughout. Education level and highest certificate are both included. Age is numeric. For boosting, education is ordered and the certificate is categorical. CatBoost handles the categorical columns directly. XGBoost and LightGBM receive the same training-fitted sparse one-hot representation. Conclusions compare these implementations including preprocessing.
* The three families each get 24 stratified parameter draws. Reuse the same list across the four scale and loss combinations within each family. Fit and select each combination independently. Log targets use the direct exponential when scored in RM. No survey weights enter primary fitting or selection.
* A trajectory has 24 checkpoints from 100 to 2,400 trees. Choose the candidate and the checkpoint by the average of three unrounded validation MAEs in RM, respecting the tie order in `protocol.json`. The 1,200 comparison only restricts the eligible checkpoints on the same trajectories. It does not recreate an earlier protocol. Earlier short fits could use different CatBoost defaults, so a CatBoost refit uses the full horizon and retains the selected prefix.
* Each outer fold evaluates 12 tuned tree procedures and nine controls. A second prediction chooses one of all 21 methods using only the inner partitions of that fold. The full development choice repeats the inner rule on all available development rows. Its inner score was used for selection. Report the outer scores as the development performance estimates.
* The 24 draws continue the earlier budget and allow balanced marginal coverage of each discrete axis. The selected ranges, fixed seed and step size limit the conclusions. The candidate prefix table compares inner minima and cannot demonstrate optimality.

## Reading the results

| File | Meaning |
|---|---|
| `protocol.json`, `splits.csv`, `candidates.csv` | Input contract, environment, fold fingerprints and the 72 sampled settings |
| `inner_curves.csv`, `linear_inner.csv` | The three validation errors at each checkpoint and the training-side linear controls. Timing is repeated across checkpoints of one trajectory |
| `best_inner.csv`, `joint_selection.csv` | Selected settings. Scope 1–5 means the outer training portion. Scope 0 uses all development records |
| `outer_scores.csv`, `rule_scores.csv` | Pooled outer predictions for each method and for the joint decision rule |
| `fold_scores.csv`, `paired_by_fold.csv` | Fold-specific scores and differences, alternative minus selected method. A negative MAE difference favours the alternative |
| `budget_path.csv`, `round_boundary.csv`, `round_check_oof.csv` | Smaller candidate prefixes, inner choices under two caps, and paired outer results for both caps. Fold 0 on a score table means pooled outer predictions |
| `weight_training.csv`, `survey_decomposition.csv` | Matched comparison with mean-one training weights. For the primary fits, replace state shares first and reweight within states second. The decomposition depends on this order |
| `grouped_sensitivity.csv` | One full-development setting, held fixed for all three fold assignments. This is a split diagnostic, not another nested performance estimate |
| `decile_errors.csv`, `predicted_decile_errors.csv` | Pay groups based on observed and predicted wages respectively. Signed error is predicted minus observed. Ties in predicted ranks are resolved using original row order |
| `high_wage.csv`, `pair_counts.csv` | High-pay detection and matched comparisons. Severe means at least 30% below actual pay. Close means within 10%. Each match uses the same outer fold and actual top decile, with the larger pay at most 1.05 times the smaller pay |
| `subgroups_n20.csv`, `industry_occupation_n20.csv` | The six Week 9 breakdowns and highest-decile industry by occupation cells. Only groups with 20 or more records are shared. Full checks use all groups locally |
| `shap_*.csv`, `shap_protocol.json` | Exact group Shapley values for 512 subsets using 20 training references per fold. The nine blocks include education and certificate jointly. Explanations cover 600 sampled predictions plus every new matched pair. RM contributions use predictions transformed before averaging. Log contributions use the log prediction when applicable |
| `development_model.json`, `verification.json`, `release.json` | Full fit, replay checks and checksums. The model itself and record-level outputs stay local |

The file `week10_features.json` comes from the earlier education check. This study uses its input schema and code labels. Its historical fit description and selection flag belong to that earlier exercise. Use `protocol.json` and `development_model.json` for the current model.

## Reproduce

Use Python 3.13.7 and the package versions listed in `requirements-week10-selection.txt`. The training protocol checks runtime versions, source hashes and the development-only row signature. Some systems require the OpenMP runtime for LightGBM and XGBoost. From the project root, in your Python environment, run

```sh
python3 -m pip install -r requirements-week10-selection.txt
cd notebook
python3 -m week10_selection.release
python3 -m week10_selection.checks
```

The first check verifies published files and the second uses artificial data. To redraw only the figures from aggregate tables, run `python3 -m week10_selection.figures` in a working copy. Plot metadata or fonts can differ by system.

For a full rerun, use a separate clean copy and supply the authorised survey extract locally as `data/fulldata.csv`. The loader uses archived positions to select development lines before parsing fields. For the existing project, the nine original linear scores are also cross-checked when available. From `notebook/` run

```sh
python3 -u -m week10_selection.run --workers 4
```

The full search takes hours. To resume the search after interruption run `python3 -u -m week10_selection.run --start search --workers 4`. Do not start a second copy of the same run. The search validates saved trajectories before reuse. Timings and binary model checksums can change between runs. If changing the design, preserve v1 and start a different version.

The trained predictor expects the recoded ten-column DataFrame in the order described by the input schema. Load only your own trusted joblib after checking its digest. There is no scoring entry point for reserved records.

## Sources

* DOSM, *Record Layout SGU 2022r*, supplied with the research data, variables 8 and 9.
* [Nested cross-validation, scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) and [Cawley & Talbot (2010)](https://jmlr.org/papers/v11/cawley10a.html) describe selection and evaluation.
* [CatBoost staged predictions](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_staged_predict), [XGBoost objectives](https://xgboost.readthedocs.io/en/stable/parameter.html) and [LightGBM objectives](https://lightgbm.readthedocs.io/en/latest/Parameters.html) document the model interfaces.
* [Jullum, Redelmeier & Aas](https://arxiv.org/abs/2106.12228) discuss Shapley explanations for feature groups. Here the finite background is drawn from the training portion of each fold. Other dependencies between blocks can still be broken, so interpretations concern model predictions only.

This release excludes source microdata, fitted models, identifiers, predictions for individuals and caches. Do not upload a local data directory or already staged survey files.
