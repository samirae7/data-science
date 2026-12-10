"""Step 3 – c. Wrapper: sequential forward selection (SFS, forward feature selection).

Starts with no feature and adds, in each step, the feature that increases the inner-CV
macro F1 the most. The order in which the features are added is the ranking
(rank 1 = added first = most important).

SFS only needs fit() and predict(), so it works with EVERY model (LogReg, kNN, SVM,
random forest) - unlike RFE, which needs a built-in feature importance.

To limit the runtime, SFS runs forward up to K_MAX features. The remaining features
share the last ranks (average rank), which does not affect the top features.

build = function that returns a fresh model pipeline. Default: the random forest from models.py.
In model_comparison.py, the model of each candidate is passed in (model-specific selection)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.model_selection import cross_val_score
from config import SCORING, INNER_CV, RESULTS, load_train
from models import MODELS

RF = MODELS["RandomForest"][0]          # default model when the script runs on its own

K_MAX = 12        # SFS adds features until K_MAX features are selected


def _single_core(build):
    """Fresh model; the classifier uses 1 core, because the candidates already run in parallel."""
    model = build()
    est_name = model.steps[-1][0]
    if "n_jobs" in model.steps[-1][1].get_params():
        model.set_params(**{f"{est_name}__n_jobs": 1})
    return model


def _score(build, X, y, cols, cv):
    return cross_val_score(_single_core(build), X[cols], y, cv=cv, scoring=SCORING).mean()


def sfs_ranking(X, y, cv=INNER_CV, build=RF, k_max=K_MAX, verbose=False):
    """Forward selection with the model from build(). Returns a DataFrame (index = feature)
    with rank_sfs and the inner-CV macro F1 after adding each feature."""
    selected, remaining, scores = [], list(X.columns), []
    k_max = min(k_max, len(remaining))
    for step in range(1, k_max + 1):
        # try every remaining feature together with the features selected so far (in parallel)
        cand = Parallel(n_jobs=-1)(delayed(_score)(build, X, y, selected + [f], cv)
                                   for f in remaining)
        best = int(np.argmax(cand))
        selected.append(remaining.pop(best))
        scores.append(cand[best])
        if verbose:
            print(f"  step {step:2d}: + {selected[-1]:9s} macro F1 = {cand[best]:.3f}")

    ranking = pd.DataFrame(index=X.columns)
    ranking["rank_sfs"] = (len(selected) + 1 + len(X.columns)) / 2      # not reached: shared last rank
    ranking.loc[selected, "rank_sfs"] = range(1, len(selected) + 1)
    ranking["sfs_f1_after_adding"] = pd.Series(scores, index=selected)
    ranking.index.name = "feature"
    return ranking.sort_values("rank_sfs")


def run():
    """Step 3: SFS ranking + plot (random forest, whole training set)."""
    X, y = load_train()
    ranking = sfs_ranking(X, y, verbose=True)
    ranking.to_csv(RESULTS / "fs3_sfs.csv")                         # -> step 4
    print("\nSFS ranking (1 = added first = most important):")
    print(ranking.round(3).to_string())

    r = ranking.dropna(subset=["sfs_f1_after_adding"])
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(r) + 1), r["sfs_f1_after_adding"], marker="o")
    plt.xticks(range(1, len(r) + 1), [f"{i}\n{f}" for i, f in enumerate(r.index, 1)], fontsize=8)
    plt.xlabel("Number of features (k) and the feature added at each step")
    plt.ylabel("Macro F1 (inner 5-fold CV)")
    plt.title("c. Wrapper: sequential forward selection (random forest)")
    plt.tight_layout()
    plt.savefig(RESULTS / "fs3_sfs.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run()
