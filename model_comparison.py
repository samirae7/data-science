"""Model comparison with MODEL-SPECIFIC feature selection and hyperparameter tuning in a nested CV
(macro F1 + ROC/AUC).

For each model in models.py and each of the 5 OUTER folds (same OUTER_CV as main.py):
  1. feature selection:  select_features() (fs1–fs5) WITH THIS MODEL on the outer-training part
                         -> features selected for this model in this fold
  2. inner loop:         GridSearchCV (INNER_CV) tunes the hyperparameters on the outer-training part
  3. outer loop:         the tuned model is evaluated on the outer test fold
                         (macro F1 + predicted probabilities for ROC/AUC)
  twice: (a) all 21 features   (b) the features selected for this model in this fold
  -> every model gets its own selection, so the selection does not favour one model, and the
     outer test fold is never used for the selection or the tuning: no selection bias.

Feature selection per model - exactly the same procedure for every model (fs1–fs5):
  - filter:    mutual information (model-independent)
  - embedded:  permutation importance with the model itself
  - wrapper:   sequential forward selection (SFS) with the model itself
  - consensus of the 3 rankings -> top-k curve with the model itself -> k (one-standard-error rule)
  Each model is used with its default hyperparameters during the selection (tuning follows after).
  "selected" = the features selected FOR THIS MODEL: the random forest is evaluated with the
  random-forest selection, logistic regression with the logistic-regression selection, etc.

ROC / AUC for 3 classes: one-vs-rest (OvR). Each class gets its own ROC curve
("this class" vs. "the other two"); the macro AUC is the mean of the 3 class AUCs.

The dummy (always "normal") learns nothing from the features: it gets no selection and uses
all 21 features in both columns. It is the lower reference every model has to beat.

Corrected resampled paired t-test (Nadeau and Bengio, 2003). All models are scored on the same
5 outer folds, so the scores are paired (per fold: a minus b). The folds share training data,
so the differences are not independent: the corrected test widens the variance from 1/n to
1/n + n_test/n_train (= 1/4 for 5-fold CV). A 95 % interval that contains 0 = not separated.
  (1) per model: own selected features vs. all 21 features (does the selection cost performance?)
    (2) best model vs. every other model (incl. the dummy), each with its OWN selected features
      (the dummy has no selection and uses all 21)

Afterwards the best model (highest macro F1 with its OWN selected features, the dummy excluded) gets its final
feature selection and tuning on the whole training set -> final_model.json (for final_evaluation.py).
The test set is never used here.
"""
import os
import json
import warnings

# Silence the FutureWarning of SVC(probability=True) (deprecated since scikit-learn 1.9).
# Set as environment variable as well, so the parallel worker processes (n_jobs=-1) inherit it.
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

from config import FEATURES, OUTER_CV, INNER_CV, SCORING, RESULTS, CLASS_NAMES, load_train
from models import MODELS
from fs5_topk_curve import select_features, plot_topk_curve
from fs4_consensus import plot_consensus

warnings.filterwarnings("ignore", category=UserWarning)   # e.g. convergence messages
CLASSES = [1, 2, 3]                                        # NSP: Normal, Suspect, Pathologic
SETS = ["all 21", "selected"]


def tune(name, X, y):
    """Inner loop: grid search with INNER_CV. Returns the fitted search."""
    build, grid = MODELS[name]
    return GridSearchCV(build(), grid, cv=INNER_CV, scoring=SCORING, n_jobs=-1).fit(X, y)


def paired_test(scores_a, scores_b, n_test_over_n_train):
    """Corrected resampled paired t-test (Nadeau and Bengio, 2003).
    Returns the mean difference a - b, its 95 % interval and the two-sided p-value."""
    diff = np.asarray(scores_a) - np.asarray(scores_b)
    n = len(diff)
    se = ((1 / n + n_test_over_n_train) * diff.var(ddof=1)) ** 0.5
    if se == 0:                                    # identical scores in every fold
        return diff.mean(), (diff.mean(), diff.mean()), 1.0
    statistic = diff.mean() / se
    pvalue = 2 * stats.t.sf(abs(statistic), n - 1)
    half = stats.t.ppf(0.975, n - 1) * se
    return diff.mean(), (diff.mean() - half, diff.mean() + half), pvalue


def paired_tests(res, best, n_test_over_n_train):
    """(1) every model: selected - all 21; (2) best model - every other model, per feature set."""
    rows = []
    folds = lambda m, s, metric: (res[(res.model == m) & (res.features == s)]
                                  .sort_values("outer_fold")[metric].values)
    for metric in ["f1_macro", "auc_macro"]:
        for m in MODELS:
            if m == "Dummy":
                continue
            d, (lo, hi), p = paired_test(folds(m, "selected", metric), folds(m, "all 21", metric),
                                         n_test_over_n_train)
            rows.append({"test": "selected vs. all 21", "comparison": f"{m}: selected - all 21",
                         "features": "-", "metric": metric, "mean_diff": d, "ci95_low": lo,
                         "ci95_high": hi, "p_value": p, "separated": not (lo <= 0 <= hi)})
        for s in ["selected"]:                 # best model vs. others, each with its OWN selection
            for other in MODELS:
                if other == best:
                    continue
                d, (lo, hi), p = paired_test(folds(best, s, metric), folds(other, s, metric),
                                             n_test_over_n_train)
                rows.append({"test": "best vs. other", "comparison": f"{best} - {other}",
                             "features": s, "metric": metric, "mean_diff": d, "ci95_low": lo,
                             "ci95_high": hi, "p_value": p, "separated": not (lo <= 0 <= hi)})
    return pd.DataFrame(rows)


def print_tests(tests):
    for r in tests.itertuples():
        p = "< 0.001" if r.p_value < 0.001 else f"= {r.p_value:.3f}"
        feats = "" if r.features == "-" else f"[{r.features}]"
        print(f"    {r.comparison:32s} {feats:11s} {r.metric:9s} {r.mean_diff:+.3f}   "
              f"95 % CI [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]   p {p}"
              f"{'' if r.separated else '   (not separated)'}")


def plot_roc(y_true, oof_proba, set_name, path):
    """One subplot per class (one-vs-rest), one curve per model, AUC in the legend."""
    y_bin = label_binarize(y_true, classes=CLASSES)          # n x 3 matrix of 0/1
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), sharey=True)
    for c, (ax, cls_name) in enumerate(zip(axes, CLASS_NAMES)):
        for name in MODELS:
            p = oof_proba[(name, set_name)][:, c]
            fpr, tpr, _ = roc_curve(y_bin[:, c], p)
            ax.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC = {roc_auc_score(y_bin[:, c], p):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance (AUC = 0.5)")
        ax.set_title(f"{cls_name} vs. rest")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_aspect("equal")
    axes[0].set_ylabel("True positive rate (sensitivity)")
    fig.suptitle(f"ROC curves, one-vs-rest ({set_name} features, out-of-fold predictions, nested CV)")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_selection(sel_counts, n_outer, path):
    """Heatmap: in how many outer folds each feature was selected, per model."""
    fig, ax = plt.subplots(figsize=(7, 9))
    im = ax.imshow(sel_counts.values, cmap="Blues", vmin=0, vmax=n_outer, aspect="auto")
    ax.set_xticks(range(sel_counts.shape[1]), sel_counts.columns)
    ax.set_yticks(range(sel_counts.shape[0]), sel_counts.index)
    for i in range(sel_counts.shape[0]):
        for j in range(sel_counts.shape[1]):
            v = sel_counts.iloc[i, j]
            ax.text(j, i, int(v), ha="center", va="center",
                    color="white" if v > n_outer / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label=f"Selected in how many of the {n_outer} outer folds")
    ax.set_title("Model-specific feature selection (nested CV)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run():
    """Model comparison (model-specific selection, nested CV, tuning, macro F1, ROC/AUC) + final model."""
    X, y = load_train()
    n_outer = OUTER_CV.get_n_splits()
    rows, selected_rows = [], []
    # out-of-fold probabilities: one row per training sample, filled fold by fold
    oof_proba = {(m, s): np.zeros((len(y), len(CLASSES))) for m in MODELS for s in SETS}

    # ---------------- Nested CV ----------------
    for fold, (tr, te) in enumerate(OUTER_CV.split(X, y), start=1):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        print(f"===== Outer fold {fold}/{n_outer}")

        for name, (build, _) in MODELS.items():
            # 1. model-specific feature selection on the outer-training part only
            if name == "Dummy":              # learns nothing from the features -> no selection
                selected = FEATURES
            else:
                print(f"  {name}: feature selection ...", flush=True)
                selected, details = select_features(X_tr, y_tr, build=build)
                selected_rows.append({"outer_fold": fold, "model": name, "k": len(selected),
                                      "kendall_w": round(details["kendall_w"], 3),
                                      "selected": ", ".join(selected)})
            feature_sets = {"all 21": FEATURES, "selected": selected}

            for set_name, feats in feature_sets.items():
                search = tune(name, X_tr[feats], y_tr)                        # 2. inner loop
                model = search.best_estimator_
                pred = model.predict(X_te[feats])                             # 3. outer test
                proba = model.predict_proba(X_te[feats])                      # columns = 1, 2, 3
                oof_proba[(name, set_name)][te] = proba

                f1 = f1_score(y_te, pred, average="macro")
                auc = roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
                aucs = roc_auc_score(label_binarize(y_te, classes=CLASSES), proba, average=None)
                rows.append({"outer_fold": fold, "model": name, "features": set_name,
                             "k": len(feats), "f1_macro": f1, "auc_macro": auc,
                             **{f"auc_{c.lower()}": a for c, a in zip(CLASS_NAMES, aucs)},
                             "balanced_accuracy": balanced_accuracy_score(y_te, pred),
                             "inner_best_f1": search.best_score_,
                             "best_params": json.dumps({p.replace("model__", ""): v for p, v
                                                        in search.best_params_.items()})})
                print(f"  {name:16s} {set_name:8s} (k = {len(feats):2d})  "
                      f"macro F1 = {f1:.3f}  macro AUC = {auc:.3f}")

    # ---------------- Results ----------------
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "model_comparison_folds.csv", index=False)
    sel = pd.DataFrame(selected_rows)
    sel.to_csv(RESULTS / "model_comparison_selected_features.csv", index=False)

    metrics = ["f1_macro", "auc_macro", "auc_normal", "auc_suspect", "auc_pathologic"]
    summary = res.groupby(["model", "features"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(RESULTS / "model_comparison_summary.csv", index=False)

    wide = summary.pivot(index="model", columns="features")
        # ranking and best model: macro F1 with each model's OWN selected features
    order = wide[("f1_macro_mean", "selected")].sort_values(ascending=False).index

    print("\n" + "=" * 80)
    print("MODEL COMPARISON (outer test folds, mean ± SD over 5 folds)")
    print("=" * 80)
    print(f"{'':16s} {'macro F1':^27s} {'macro AUC (OvR)':^27s}")
    print(f"{'model':16s} {'all 21':>13s} {'selected':>13s} {'all 21':>13s} {'selected':>13s}")
    for m in order:
        cells = [f"{wide.loc[m, (f'{met}_mean', s)]:.3f}±{wide.loc[m, (f'{met}_std', s)]:.3f}"
                 for met in ["f1_macro", "auc_macro"] for s in SETS]
        print(f"{m:16s} " + " ".join(f"{c:>13s}" for c in cells))
    print("\nAUC per class (selected features):")
    print(wide.loc[order, [(f"auc_{c.lower()}_mean", "selected") for c in CLASS_NAMES]]
          .set_axis(CLASS_NAMES, axis=1).round(3).to_string())
    print("\nChosen hyperparameters per outer fold (selected features):")
    print(res[res.features == "selected"].pivot(index="outer_fold", columns="model",
                                               values="best_params").to_string())

    # Selection per model: how many features (k) and how often each feature was selected
    print("\nNumber of selected features k per outer fold:")
    print(sel.pivot(index="outer_fold", columns="model", values="k").to_string())
    counts = pd.DataFrame(0, index=FEATURES, columns=[m for m in MODELS if m != "Dummy"])
    for r in sel.itertuples():
        for f in r.selected.split(", "):
            counts.loc[f, r.model] += 1
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    counts.index.name = "feature"
    counts.to_csv(RESULTS / "model_comparison_selection_stability.csv")
    print(f"\nSelected in how many of the {n_outer} outer folds (per model):")
    print(counts.to_string())

    # ---------------- Best model + corrected paired t-tests ----------------
    best_model = [m for m in order if m != "Dummy"][0]       # the dummy is only a reference
    print(f"\nBest model (macro F1 with its own selected features): {best_model}")
    tests = paired_tests(res, best_model, 1 / (n_outer - 1))   # n_test/n_train = 1/4
    tests.to_csv(RESULTS / "model_comparison_paired_tests.csv", index=False)
    print(f"\nCorrected paired t-tests (same {n_outer} outer folds; positive = first one higher):")
    print("  (1) each model: own selected features - all 21 features")
    print_tests(tests[tests.test == "selected vs. all 21"])
    print(f"  (2) {best_model} - each other model")
    print_tests(tests[tests.test == "best vs. other"])

    # ---------------- Final model: best model, own selection + tuning on the whole training set ----------------
    print("Final feature selection with this model on the whole training set ...")
    final_feats, final_sel = select_features(X, y, build=MODELS[best_model][0], verbose=True)
    search_all = tune(best_model, X[FEATURES], y)              # same model with all 21 features
    search_sel = tune(best_model, X[final_feats], y)           # final model: selected features
    params = lambda s: {p.replace("model__", ""): v for p, v in s.best_params_.items()}
    final = {"model": best_model, "features": final_feats,
             "best_params": params(search_sel), "inner_cv_f1": round(search_sel.best_score_, 3),
             "best_params_all21": params(search_all),
             "inner_cv_f1_all21": round(search_all.best_score_, 3),
             "kendall_w": round(final_sel["kendall_w"], 3)}
    with open(RESULTS / "final_model.json", "w") as f:
        json.dump(final, f, indent=2)
    final_sel["consensus"].to_csv(RESULTS / "final_selection_consensus.csv")
    final_sel["curve"].to_csv(RESULTS / "final_selection_topk_curve.csv", index=False)
    print(f"Final features (k = {len(final_feats)}): {final_feats}")
    print(f"Kendall's W (agreement of the 3 methods): {final_sel['kendall_w']:.2f}")
    print(f"Hyperparameters  selected features: {final['best_params']}  | "
          f"all 21 features: {final['best_params_all21']}")
    print(f"-> saved to {RESULTS / 'final_model.json'} (for the final evaluation on the test set)")

    # plots of the final feature selection (best model, whole training set) for the report
    plot_consensus(final_sel["consensus"], RESULTS / "final_selection_consensus.png",
                   title=f"Feature rank per method ({best_model}, whole training set)")
    plot_topk_curve(final_sel["curve"], final_sel["k"], RESULTS / "final_selection_topk_curve.png",
                    title=f"Top-k consensus curve ({best_model}, whole training set)")

    # ---------------- Plots ----------------
    # 1. ROC curves (one figure per feature set)
    plot_roc(y, oof_proba, "selected", RESULTS / "model_comparison_roc_selected.png")
    plot_roc(y, oof_proba, "all 21", RESULTS / "model_comparison_roc_all21.png")

    # 2. Macro F1 and macro AUC side by side
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, met, label, ylim in [(axes[0], "f1_macro", "Macro F1", (0.0, 1.0)),
                                 (axes[1], "auc_macro", "Macro AUC (one-vs-rest)", (0.4, 1.0))]:
        for offset, s, lab, color in [(-0.2, "all 21", "All 21 features", "#7F7F7F"),
                                      (0.2, "selected", "Model-specific selected features", "#55A868")]:
            ax.bar(x + offset, wide.loc[order, (f"{met}_mean", s)], 0.4,
                   yerr=wide.loc[order, (f"{met}_std", s)], capsize=3, label=lab, color=color)
        ax.set_xticks(x, order)
        ax.set_ylim(*ylim); ax.set_ylabel(f"{label} on outer test folds (mean ± SD)")
        ax.set_title(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)   # one legend, below
    fig.suptitle("Model comparison (nested CV, model-specific feature selection, tuned in the inner loop; "
                 "Dummy = always 'Normal')")
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(RESULTS / "model_comparison.png", dpi=150)
    plt.close()

    # 3. Which features were selected for which model
    plot_selection(counts, n_outer, RESULTS / "model_comparison_selection_stability.png")


if __name__ == "__main__":
    run()
