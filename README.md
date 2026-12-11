# CTG project: which features predict the fetal state?
 
AS26 Foundations of Data Science, group project.
Group G8: Mahela Büchi, Alina Eichenberger, Samira Eugster, Lara Staub
 
**Research question:** Which CTG features (biomarkers) are most important to predict the
expert classification of the fetal state NSP (1 = normal, 2 = suspect, 3 = pathologic)?
 
## Requirements
 
Python **3.13.18** with these packages:
 
```
pandas==3.1.0
numpy==2.5.4
matplotlib==3.11.2
seaborn==0.13.2
scipy==1.18.1
statsmodels==0.15.0
scikit-learn==1.9.1
jupyter==1.1.1
imbalanced-learn==0.14.2
```
 
Install them with:
 
```bash
pip install -r requirements.txt
```
 
## How to run
 
Only one command is needed. Start it from the project folder (where `main.py` and `CTG.csv` are):
 
```bash
python main.py
```
 
`main.py` runs the whole project in the correct order and writes all results (CSV, JSON,
PNG) to the folder `results_feature_selection/`. Runtime: about 10–15 minutes on a laptop.
All random steps use fixed seeds, so every run gives the same results.
 
| Step | Script | What it does |
|---|---|---|
| 0/4 | `data_cleaning_v1.py`, `split.py` | Cleans `CTG.csv` (2,127 → 2,052 rows) and splits it 80/20 into training and test set, **grouped by recording** (`FileName`) and stratified by NSP |
| 1/4 | `fs0_correlation.py` | Spearman correlation of the 21 features (context only, nothing is removed) |
| 2/4 | `model_comparison.py` | Nested CV (5 outer × 5 inner folds, grouped by recording). For each model (LogReg, kNN, SVM, random forest) and each outer fold: model-specific feature selection (fs1–fs5), hyperparameter tuning, evaluation with all 21 and with the selected features; dummy baseline; corrected paired t-tests. The best model gets its final selection and tuning on the whole training set → `final_model.json` |
| 3/4 | `sensitivity_correlation.py` | Checks whether strongly correlated features (\|ρ\| > 0.9) in the final selection are redundant (training set only; changes nothing) |
| 4/4 | `final_evaluation.py` | Best model with all 21 vs. its selected features, trained on the whole training set and evaluated **once** on the test set |
 
## Files
 
| File | Content |
|---|---|
| `main.py` | Runs everything (the only file you need to start) |
| `config.py` | Shared settings: seed, the 21 features, grouped CV (`GroupedCV`), metric, results folder |
| `models.py` | The five model pipelines (scaling, class weights / SMOTE) and their tuning grids |
| `data_cleaning_v1.py` | Data cleaning |
| `split.py` | Grouped, stratified train/test split |
| `fs0_correlation.py` | Correlation analysis |
| `fs1_mutual_information.py` | Filter: mutual information |
| `fs2_rf_importance.py` | Embedded: permutation importance of the given model |
| `fs3_sfs.py` | Wrapper: sequential forward selection with the given model |
| `fs4_consensus.py` | Consensus ranking of the three methods, Kendall's W |
| `fs5_topk_curve.py` | Top-k curve, one-standard-error rule, `select_features()` |
| `model_comparison.py` | Model comparison in the nested CV, t-tests, final model |
| `sensitivity_correlation.py` | Redundancy check of correlated features |
| `final_evaluation.py` | Final evaluation on the test set |
| `check_setup.py`, `check_leakage.py` | Optional checks (setup and data leakage); not needed to reproduce the results |
 
## Notes on the method
 
- **No leakage:** only the 21 measurement features enter the models (expert labels CLASS,
  A–SUSP, time stamps b, e and LBE are excluded). Scaling and balancing sit inside the model
  pipelines, so they are fitted on training folds only.
- **Grouped by recording:** the data contain about six segments per recording. All splits
  (train/test, outer and inner CV) keep all segments of one recording together.
- **Test set used once:** only `final_evaluation.py` loads the test set, after all
  decisions (features, model, hyperparameters) are fixed in `final_model.json`.
- **Metric:** macro F1 (each class counts equally despite the class imbalance), plus
  balanced accuracy, ROC AUC and PR AUC.