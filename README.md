# Predicting monthly pay of employees in Malaysia

Final year project, SIT3025, Universiti Malaya. Machine learning on the DOSM Salaries and Wages Survey 2022.
马来西亚雇员月薪预测，毕业论文的代码、汇总结果和图。

## Where to find things · 我想找什么

| Looking for | 找什么 | Folder |
|---|---|---|
| Figures in the thesis | 论文用图 | [论文用图_第10版](<04_论文图表_Figures/论文用图_第10版_最新_Thesis_Figures_v10>) |
| Main results, Week 10 | 正式结果 | [week10_f0/v1/public](<03_代码与结果_Code_Results/results/week10_f0/v1/public>) |
| Further checks, Week 11 | 补充实验 | [week11_checks/v1/public](<03_代码与结果_Code_Results/results/week11_checks/v1/public>) |
| Notebooks and programs | 每周笔记本和程序 | [notebook](<03_代码与结果_Code_Results/notebook>) |
| Figures drawn each week | 每周笔记本画的图 | [每周笔记本的图](<04_论文图表_Figures/每周笔记本的图_Weekly_Notebook_Figures>) |
| Code as first uploaded, Weeks 3 to 8 | 最初上传的每周代码 | [GitHub每周代码](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code>) |

Folder numbers match the private project library, so some numbers are absent here. 文件夹编号和本地资料库一致，所以这里的编号不连续。

## How to read the results · 怎样看结果

- The main results are in `week10_f0`. Results from Weeks 3 to 9 are earlier steps and are kept for reference.
- Model comparisons use 21,940 development records with nested cross-validation.
- The other 5,485 records were used for early comparisons in Weeks 4 and 5. They are not an untouched test set.

## Names · 文件名

Programs read some notebooks, scripts and result files by name. Those keep their English names. [notebook](<03_代码与结果_Code_Results/notebook/00_中文说明_Folder_Guide.txt>) and [results](<03_代码与结果_Code_Results/results/00_中文说明_Folder_Guide.txt>) each have a guide in Chinese.

## What is not here · 没有放上来的内容

- The survey file, any table with one row per employee, and fitted models. The survey data are restricted.
- The highest single wage, and the lowest and highest wage columns in the wage decile tables.
- A few notebook outputs that showed individual records or points for single employees. The code in those cells is unchanged, and a short note marks each place.

To run the programs, an authorised user places the survey file at `03_代码与结果_Code_Results/data/fulldata.csv` and installs `requirements-week10-f0.txt` in a `.venv-f0` environment. Most programs also need local files that are not included here.

## Links in earlier reports · 以前报告里的链接

Files moved on 31 December 2026. Earlier links map to these places.

| Earlier path | Now |
|---|---|
| `01_data_exploration.ipynb` | [第03周_数据探索_Week03/01_data_exploration.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第03周_数据探索_Week03/01_data_exploration.ipynb>) |
| `02_ML_Model_Comparison.ipynb` | [第03周_模型比较_Week03/02_ML_Model_Comparison.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第03周_模型比较_Week03/02_ML_Model_Comparison.ipynb>) |
| `Week4 machine learning.ipynb` | [第04周_机器学习_Week04/Week4 machine learning.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第04周_机器学习_Week04/Week4 machine learning.ipynb>) |
| `week5/` | [第05周_分析_Week05/week5_results](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第05周_分析_Week05/week5_results>) |
| `week5_analysis.ipynb` | [第05周_分析_Week05/week5_analysis.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第05周_分析_Week05/week5_analysis.ipynb>) |
| `week6_extended_nested_cv.ipynb` | [第06周_调参_Week06/week6_extended_nested_cv.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第06周_调参_Week06/week6_extended_nested_cv.ipynb>) |
| `week6_hyperparameter_tuning.ipynb` | [第06周_调参_Week06/week6_hyperparameter_tuning.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第06周_调参_Week06/week6_hyperparameter_tuning.ipynb>) |
| `week7_catboost_diagnostics.ipynb` | [第07周_CatBoost诊断_Week07/week7_catboost_diagnostics.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第07周_CatBoost诊断_Week07/week7_catboost_diagnostics.ipynb>) |
| `week8_adaptive_model_tuning.ipynb` | [第08周_调参与损失函数_Week08/week8_adaptive_model_tuning.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第08周_调参与损失函数_Week08/week8_adaptive_model_tuning.ipynb>) |
| `week8_catboost_loss_comparison.ipynb` | [第08周_调参与损失函数_Week08/week8_catboost_loss_comparison.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第08周_调参与损失函数_Week08/week8_catboost_loss_comparison.ipynb>) |
| `week8_catboost_loss_experiment.py` | [第08周_调参与损失函数_Week08/week8_catboost_loss_experiment.py](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第08周_调参与损失函数_Week08/week8_catboost_loss_experiment.py>) |
| `week8_catboost_round_boundary.ipynb` | [第08周_调参与损失函数_Week08/week8_catboost_round_boundary.ipynb](<08_旧版存档_Old_Versions/GitHub每周代码_GitHub_Weekly_Code/第08周_调参与损失函数_Week08/week8_catboost_round_boundary.ipynb>) |
