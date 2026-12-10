"""Step 2 – b. Embedded: model importance in the inner CV (for EVERY model).
   (i)  Gini importance (only for tree models, e.g. the random forest) -> reported for comparison only
   (ii) Permutation importance on the validation fold                  -> enters the consensus (step 4)

build = function that returns a fresh model pipeline. Default: the random forest from models.py.
In model_comparison.py, the model of each candidate is passed in (LogReg, kNN, SVM, random forest),
so the permutation importance is measured with THAT model (model-specific feature selection).
Permutation importance works for every model, because it only needs predict().
(The file name still says "rf" because run() draws the random-forest plot for the report.)"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from config import INNER_CV, SEED, SCORING, RESULTS, load_train
from models import MODELS

RF = MODELS["RandomForest"][0]          # default model when the script runs on its own


def model_importance(X, y, cv=INNER_CV, seed=SEED, n_repeats=10, verbose=False, build=RF):
    """Gini (if available) + permutation importance of the model from build(), averaged over the cv folds.
    Returns (ranking DataFrame, array of the macro F1 per fold)."""
    fold_f1, gini, perm = [], [], []
    for fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        model = build().fit(X.iloc[tr], y.iloc[tr])
        f1 = f1_score(y.iloc[va], model.predict(X.iloc[va]), average="macro")
        fold_f1.append(f1)
        estimator = model.steps[-1][1]                    # last pipeline step = the classifier
        gini.append(getattr(estimator, "feature_importances_", np.full(X.shape[1], np.nan)))
        # n_jobs=-1: the features are permuted in parallel (the models themselves use 1 core)
        r = permutation_importance(model, X.iloc[va], y.iloc[va], scoring=SCORING,
                                   n_repeats=n_repeats, random_state=seed, n_jobs=-1)
        perm.append(r.importances_mean)
        if verbose:
            print(f"Fold {fold} macro F1: {f1:.3f}")

    gini = pd.DataFrame(gini, columns=X.columns)
    perm = pd.DataFrame(perm, columns=X.columns)
    ranking = pd.DataFrame({
        "gini_mean": gini.mean(), "gini_std": gini.std(),
        "perm_mean": perm.mean(), "perm_std": perm.std(),
        "perm_folds_positive": (perm > 0).sum(),   # stability: folds with importance > 0
    })
    ranking["rank_gini"] = ranking["gini_mean"].rank(ascending=False, method="min")  # NaN if no Gini
    ranking["rank_perm"] = ranking["perm_mean"].rank(ascending=False, method="min").astype(int)
    ranking = ranking.sort_values("rank_perm")
    ranking.index.name = "feature"
    return ranking, np.array(fold_f1)


def run():
    """Step 2: Gini + permutation importance + plot (random forest, whole training set)."""
    X, y = load_train()
    ranking, fold_f1 = model_importance(X, y, verbose=True)
    print(f"Average CV macro F1 (random forest, all 21 features): {fold_f1.mean():.3f} ± {fold_f1.std():.3f}\n")
    ranking.to_csv(RESULTS / "fs2_rf_importance.csv")              # -> step 4
    print("RF importance (Gini and permutation, mean over 5 folds):")
    print(ranking.round(4).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, col, title, color in [(axes[0], "gini", "Gini importance (comparison only)", "#DD8452"),
                                  (axes[1], "perm", "Permutation importance (drop in macro F1)", "#55A868")]:
        r = ranking.sort_values(f"{col}_mean")
        ax.barh(r.index, r[f"{col}_mean"], xerr=r[f"{col}_std"], color=color)
        ax.set_title(title)
    fig.suptitle("b. Embedded: random forest importance (5-fold CV, training set)")
    plt.tight_layout()
    plt.savefig(RESULTS / "fs2_rf_importance.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run()
