# SIT3025 | Wage prediction in Malaysia, Week 10

[Open the executed notebook](notebook/week10_development_review.ipynb) to inspect the split audit, linear baselines and the replay of the Week 6 model comparison. All results use 21,940 development records. The reserved partition was excluded. No private survey file, fitted model or row-level output is included.

## Results at a glance

- 286 records belong to 136 exact-match groups. In the historical split 237 validation rows have an exact training match. Keeping each group together raises fixed-setting CatBoost MAE by RM 1.48 overall. The restricted field list cannot identify individuals.
- With the same ten inputs and log absolute loss, median regression achieves MAE of RM 857.35 and CatBoost RM 718.87. The CatBoost reference uses each fold's own earlier settings. The duplicate check uses one fixed setting throughout.
- Adding certificate improves all ten Week 6 specifications. The pooled MAE ordering stays the same at fixed settings. Hyperparameters were selected earlier using nine inputs. This exercise does not establish the winner of an independent search with ten inputs.

## Reproduction

The notebook defaults to the included aggregate outputs and can run without the original survey. Open it in PyCharm or Jupyter and run all cells with `REFIT = False`. All plotted data are in [the aggregate results directory](results/week10/development_review/v1/).

The local environment used Python 3.13.7. Package versions are recorded in [requirements-week10.txt](requirements-week10.txt) and the run manifest. The commands below assume a fresh environment on macOS or Linux. The boosting libraries require their platform's native runtime, including OpenMP where applicable.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-week10.txt
```

An authorised full rerun requires the unmodified local DOSM 2022 extract at `data/fulldata.csv`. Never commit this file. The code checks the development rows, split identities, target deciles, schema and archived scores. Split positions assume the original 27,425-row order and one CSV record per physical line. Only the 21,940 approved development lines enter the parser. Use `REFIT = True` in a fresh kernel or run the modules from the repository root.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
cd notebook
python3 -m week10_methods.duplicates --workers 2
python3 -m week10_methods.linear
python3 -m week10_methods.comparison
python3 -m week10_methods.ranking --workers 2
python3 -m week10_methods.figures
python3 -m week10_methods.verify
```

The optional `--compare` argument of the first command accepts paths to other local copies. The three source comparisons in the original run used the desktop copy, the copy in the original files folder and the download, in that order. They refer to the same source file. Running without extra copies cannot independently verify those other files. The original comparison is retained in `source_check.csv`.

## What each module does

| Module | Scope |
| --- | --- |
| data.py | Rebuilds the development order, validates archived split fingerprints and recodes occupation and industry. |
| duplicates.py | Compares literal and parsed row equality, tests two grouping rules and measures both subgroup and pooled errors. |
| linear.py | Fits median, OLS and unpenalised median regression, with training-only age centring, coding and log retransformation. |
| comparison.py | Compares log-absolute models on the same records. Verified previous predictions are used if available locally. A standalone run refits them. |
| ranking.py | Refits five families across two scales, two feature sets and five folds using the original settings. |
| figures.py | Builds three charts from the aggregate CSV files. |
| verify.py | Verifies coefficients via equivalent OLS predictions, median regression objectives, fold membership, scalar metrics and published archive comparisons. |

The ten inputs are specified in `notebook/week10_features.json`. Its fit field describes the certificate experiment only. The Week 6 family replay uses squared loss. The file `notebook/week10_methods/archive.json` stores the fold-specific hyperparameters recovered from Week 6 candidate summaries, Week 9 log-absolute settings, the single frozen setting for split sensitivity, reference MAEs and fingerprints. The matched comparison uses fold 0 to denote the pooled rows. Individual outer folds are numbered 1–5.

A single copy of the features can have several valid salaries. The exact-15 check uses both wage columns solely to diagnose matches. The alternative 13-field check removes both wage columns before grouping. Neither grouping key enters the prediction model. The original folds are retained to compare against the historical benchmark. Matching rows do not establish identity.

All training is unweighted. Weighted MAE uses the survey weight only for scoring. Mean error is prediction minus observation. D10 denotes the highest tenth of actual development wages. The linear design uses nominal dummies for education alongside certificate and removes the extra redundant no-formal-education indicator. Expanding age to a quadratic keeps the same raw inputs. The tables distinguish this from a linear age term. Raw negative OLS forecasts are retained, with zero-floor sensitivity reported separately.

## Privacy and interpretation

Keep the entire `data/` directory and every `private/` directory outside version control. The included ignore rules apply to untracked files. Verify the staged file list in an existing repository. The archive intentionally omits per-person predictions, model caches, original survey rows and Git metadata.

This is development evidence conditional on the earlier choices and sample. Model rankings may change under new tuning, choice of metric or survey weighting. No held-out score or claim of independent confirmation is provided.

## Method references

- DOSM, Record Layout SGU 2022r, variables 8 and 9. [2022 survey release](https://www.dosm.gov.my/portal-main/release-content/salaries-and-wages-survey-report-2022).
- [Duan (1983), Smearing Estimate](https://doi.org/10.1080/01621459.1983.10478017).
- [SciPy HiGHS linear programming](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html) and [scikit-learn QuantileRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html).

