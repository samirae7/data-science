"""Sensitivity analysis: are strongly correlated features in the final selection redundant?

Question: the final selection of the best model (final_model.json, model_comparison.py) may
contain features that are strongly correlated with each other (e.g. Mean, Median and Mode of the heart-rate
histogram). Does the model lose performance if only one feature per correlated group is kept?

Method (training set only, the test set is not used):
  1. Spearman correlation between the final features.
  2. Pruned set: go through the final features in their consensus order and keep a feature
     only if |rho| <= THRESHOLD with every feature already kept (so the best-ranked feature
     of each correlated group stays).
  3. Score the final set, the pruned set and all 21 features with the best model and its tuned
     hyperparameters (final_model.json) on the SAME folds: 5 folds x 4 repeats = 20 macro F1 scores.
  4. Corrected paired t-test (Nadeau and Bengio, 2003), as in the course: final - pruned.
     95 % interval containing 0 = the correlated features add no measurable information.

This is an analysis, not a selection step: the final selection is NOT changed. It shows
whether the redundancy matters for THIS data set; it does not claim that correlated features
are always redundant.

Called by main.py before the test set evaluation. Standalone: python sensitivity_correlation.py
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score

from config import FEATURES, SEED, SCORING, RESULTS, GroupedCV, load_train
from models import MODELS
from model_comparison import paired_test

THRESHOLD = 0.9          # |Spearman rho| above which two features count as redundant
N_SPLITS, N_REPEATS = 5, 4


def prune_correlated(X, ordered_features, threshold=THRESHOLD):
    """Keep a feature only if it is not strongly correlated with an already kept one.
    Returns (kept features, dict removed feature -> (kept feature it duplicates, rho))."""
    corr = X[ordered_features].corr(method="spearman")
    kept, removed = [], {}
    for f in ordered_features:
        partner = next((k for k in kept if abs(corr.loc[f, k]) > threshold), None)
        if partner is None:
            kept.append(f)
        else:
            removed[f] = (partner, corr.loc[f, partner])
    return kept, removed


def run():
    """Final vs. pruned feature set on the training set, corrected paired t-test."""
    X, y = load_train()
    with open(RESULTS / "final_model.json") as f:
        cfg = json.load(f)
    final_feats = cfg["features"]                          # best model's own selection, consensus order

    def make_best():
        model = MODELS[cfg["model"]][0]()
        return model.set_params(**{f"model__{k}": v for k, v in cfg["best_params"].items()})

    pruned, removed = prune_correlated(X, final_feats)
    print(f"Best model: {cfg['model']}. Final selection ({len(final_feats)}): {final_feats}")
    if not removed:
        print(f"No pair with |rho| > {THRESHOLD} in the final selection -> nothing to test.")
        return
    for f, (k, rho) in removed.items():
        print(f"  {f:10s} removed: rho = {rho:.2f} with {k} (better ranked)")
    print(f"Pruned set ({len(pruned)}): {pruned}\n")

    sets = {f"final ({len(final_feats)})": final_feats,
            f"pruned ({len(pruned)})": pruned,
            f"all ({len(FEATURES)})": FEATURES}
    # grouped (whole recordings per fold), repeated with 4 different seeds = 20 splits
    cv = [s for r in range(N_REPEATS) for s in GroupedCV(N_SPLITS, SEED + r).split(X, y)]
    scores = pd.DataFrame({name: cross_val_score(make_best(), X[cols], y, cv=cv, scoring=SCORING,
                                                 n_jobs=-1)
                           for name, cols in sets.items()})           # same 20 folds for all
    scores.to_csv(RESULTS / "sensitivity_correlation_scores.csv", index=False)

    print(f"Macro F1, {N_SPLITS}-fold CV x {N_REPEATS} repeats (training set):")
    for name in scores:
        print(f"  {name:12s} {scores[name].mean():.3f} ± {scores[name].std(ddof=1):.3f}")

    names = list(scores.columns)
    d, (lo, hi), p = paired_test(scores[names[0]], scores[names[1]], 1 / (N_SPLITS - 1))
    p_txt = "< 0.001" if p < 0.001 else f"= {p:.3f}"
    print(f"\nCorrected paired t-test {names[0]} - {names[1]}: {d:+.3f}   "
          f"95 % CI [{lo:+.3f}, {hi:+.3f}]   p {p_txt}")
    verdict = ("not separated: the removed features add no measurable information"
               if lo <= 0 <= hi else "separated: the removed features change performance")
    print(f"-> {verdict}")

    with open(RESULTS / "sensitivity_correlation.json", "w") as f:
        json.dump({"model": cfg["model"], "threshold": THRESHOLD, "final": final_feats, "pruned": pruned,
                   "removed": {k: {"duplicates": v[0], "rho": round(v[1], 3)} for k, v in removed.items()},
                   "f1_mean": scores.mean().round(4).to_dict(),
                   "f1_std": scores.std(ddof=1).round(4).to_dict(),
                   "final_minus_pruned": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
                   "p_value": round(p, 4), "separated": not (lo <= 0 <= hi)}, f, indent=2)

    plt.figure(figsize=(7, 4.5))
    plt.boxplot([scores[c] for c in names])
    plt.xticks(range(1, len(names) + 1), names)
    plt.ylabel(f"Macro F1 ({N_SPLITS}-fold CV x {N_REPEATS}, training set)")
    plt.title(f"{cfg['model']}: final vs. pruned features (|rho| > {THRESHOLD} removed)\n"
              f"final - pruned: {d:+.3f}, 95 % CI [{lo:+.3f}, {hi:+.3f}], p {p_txt}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "sensitivity_correlation.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run()
