"""Main script: runs the whole project in the correct order.

    python main.py          (must be started from the project folder)

  0. Data cleaning and split
       data_cleaning_v1.py   CTG.csv -> CTG_cleaned_V1.csv (run unchanged as a script)
       split.py              stratified 80/20 train/test split (train.csv, test.csv)
  1. Correlation analysis (fs0)
       context only, nothing is selected -> run once on the whole training set
  2. Model comparison with model-specific feature selection (model_comparison.py)
       nested CV: for each of the 5 outer folds and each model (LogReg, kNN, SVM, RF):
         - feature selection with THIS model on the outer-training part (fs1–fs5:
           mutual information, permutation importance, sequential forward selection,
           consensus ranking, top-k curve with the one-standard-error rule)
         - hyperparameter tuning in the inner CV, with all 21 and with the selected features
         - evaluation on the outer test fold (macro F1, ROC/AUC)
       best model = highest macro F1 with its own selected features;
       its own feature selection and tuning on the whole training set -> final_model.json
  3. Sensitivity analysis (sensitivity_correlation.py)
       best model: final selection vs. pruned selection (|rho| > 0.9 removed), training set
       only; reports only, the selection is NOT changed
  4. Final evaluation on the test set (final_evaluation.py)
       best model with all 21 vs. with its selected features, trained on the whole
       training set, evaluated ONCE on the test set

Balancing (class weights, SMOTE for kNN) is part of every model pipeline (models.py), so it
only happens on the training part of each fold. The test set is only used in step 4.
All results (CSV, JSON, PNG) go to results_feature_selection/.
"""
import time
import runpy

from config import RESULTS


def section(title):
    print("\n" + "#" * 80 + f"\n# {title}\n" + "#" * 80, flush=True)


if __name__ == "__main__":
    start = time.time()

    section("0/4  Data cleaning (CTG.csv -> CTG_cleaned_V1.csv) and train/test split")
    # The cleaning script is run unchanged, exactly as with "python data_cleaning_v1.py"
    runpy.run_path("data_cleaning_v1.py", run_name="__main__")
    import split   # noqa: F401  runs the stratified 80/20 split once (train.csv, test.csv)

    # import the analysis modules only AFTER cleaning + split
    import fs0_correlation
    import model_comparison
    import sensitivity_correlation
    import final_evaluation

    section("1/4  Correlation analysis (fs0, context only)")
    fs0_correlation.run()

    section("2/4  Model comparison with model-specific feature selection (nested CV)")
    model_comparison.run()

    section("3/4  Sensitivity analysis: correlated features in the final selection (training set)")
    sensitivity_correlation.run()

    section("4/4  Final evaluation on the test set (used once)")
    final_evaluation.run()

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. "
          f"All results are in the folder '{RESULTS}'.")
