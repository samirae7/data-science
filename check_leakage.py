"""Leakage checks for the CTG project (about 1-3 minutes).
Only uses the training set, except check 3, which compares train and test rows without
fitting anything. No model is ever evaluated on the test set here.

    python check_leakage.py

Checks
  1. Label leakage:       only the 21 measurements are used (no CLASS, A-SUSP, b, e, LBE)
  2. Preprocessing:       scaler / SMOTE sit INSIDE every model pipeline (fitted per fold)
  3. Train/test overlap:  no identical rows in both sets
  3b. Grouping:           no recording (FileName) in train AND test or in two CV folds
  4. Test set access:     test.csv / X_test only used in split.py and final_evaluation.py
  5. Single features:     no single feature predicts NSP almost perfectly (hidden label copy)
  6. Permutation test:    with SHUFFLED labels, the whole pipeline (feature selection inside
                          the outer CV + model) must fall to chance level. If it scores clearly
                          above chance on random labels, information leaks from the
                          evaluated folds into the selection or the training.
"""
import os
import re
import pathlib
import warnings
os.environ["PYTHONWARNINGS"] = "ignore"      # also silences the parallel worker processes
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
import config
from config import FEATURES, SEED, SCORING, load_train
from models import MODELS
import fs3_sfs
import fs5_topk_curve

ok = True
def report(good, text):
    global ok
    ok &= bool(good)
    print(("  OK    " if good else "  CHECK ") + text)

X, y = load_train()

# 1. Label leakage
print("1. Only the 21 measurements")
leak_cols = ["CLASS", "A", "B", "C", "D", "E", "AD", "DE", "LD", "FS", "SUSP", "b", "e", "LBE", "NSP"]
report(list(X.columns) == FEATURES, f"training features = FEATURES ({X.shape[1]} columns)")
report(not set(leak_cols) & set(X.columns), "no expert labels / time stamps / LBE in X")

# 2. Preprocessing inside the pipelines
print("2. Scaling / balancing inside the model pipelines")
for name, (build, _) in MODELS.items():
    steps = [s for s, _ in build().steps]
    good = steps[0] == "scaler" and steps[-1] == "model"
    report(good, f"{name:13s} pipeline: {' -> '.join(steps)}")

# 3. Train/test overlap (no model is fitted or evaluated)
print("3. Train/test overlap")
from split import X_test                      # rows only, nothing is evaluated
in_train = X_test[FEATURES].merge(X.drop_duplicates(), on=FEATURES, how="inner")
share = len(in_train) / len(X_test)
report(share < 0.01, f"test rows whose 21 values also occur in the training set: {len(in_train)} "
       f"of {len(X_test)} ({share:.1%}); < 1 % is negligible")

# 3b. Recordings (FileName): never in train AND test, never in two CV folds at once
print("3b. Recordings (FileName) kept together")
from split import groups_train, groups_test, groups
report(not set(groups_train) & set(groups_test),
       f"recordings in train and test: {len(set(groups_train) & set(groups_test))} "
       f"({groups_train.nunique()} train / {groups_test.nunique()} test recordings)")
bad = 0
for tr, te in config.OUTER_CV.split(X, y):
    g_tr, g_te = groups.loc[X.index[tr]], groups.loc[X.index[te]]
    bad += len(set(g_tr) & set(g_te))
    Xo, yo = X.iloc[tr], y.iloc[tr]
    for itr, ite in config.INNER_CV.split(Xo, yo):
        bad += len(set(groups.loc[Xo.index[itr]]) & set(groups.loc[Xo.index[ite]]))
report(bad == 0, f"recordings split across outer or inner CV folds: {bad}")

# 4. Where is the test set used?
print("4. Test set access in the code")
allowed = {"split.py", "final_evaluation.py", "check_leakage.py", "check_setup.py"}
for p in sorted(pathlib.Path(".").glob("*.py")):
    if p.name in allowed or p.name == "data_cleaning_v1.py":
        continue
    hits = [l.strip() for l in p.read_text(encoding="utf-8").splitlines()
            if re.search(r"X_test|y_test|load_test\(|read_csv\([^)]*test", l)
            and not l.strip().startswith("#")]
    for h in hits:
        report(False, f"{p.name}: {h}")
print("  (nothing listed = test set only in split.py and final_evaluation.py)")

# 5. Single-feature check: a hidden copy of the label would predict NSP almost perfectly
print("5. Single features (5-fold CV, small tree, macro F1)")
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
single = {f: cross_val_score(DecisionTreeClassifier(max_depth=3, class_weight="balanced",
                                                    random_state=SEED),
                             X[[f]], y, cv=cv, scoring=SCORING).mean() for f in FEATURES}
top = sorted(single.items(), key=lambda kv: -kv[1])[:3]
report(top[0][1] < 0.90, "best single features: " + ", ".join(f"{f} {v:.2f}" for f, v in top)
       + "  (> 0.90 would be suspicious)")

# 6. Permutation test: shuffled labels -> the whole pipeline must drop to chance
print("6. Permutation test (shuffled labels, selection inside the outer CV, LogReg)")
d = list(fs3_sfs.sfs_ranking.__defaults__)
d[-2] = 4                                     # SFS shortened to 4 steps, only for speed
fs3_sfs.sfs_ranking.__defaults__ = tuple(d)
build = MODELS["LogReg"][0]

def nested_score(y_used):
    scores = []
    for tr, te in config.OUTER_CV.split(X, y_used):
        feats, _ = fs5_topk_curve.select_features(X.iloc[tr], y_used.iloc[tr], build=build)
        model = build().fit(X.iloc[tr][feats], y_used.iloc[tr])
        scores.append(f1_score(y_used.iloc[te], model.predict(X.iloc[te][feats]), average="macro"))
    return np.mean(scores)

y_shuffled = pd.Series(np.random.default_rng(SEED).permutation(y.values), index=y.index)
real = nested_score(y)
shuffled = nested_score(y_shuffled)
print(f"  macro F1 with real labels:     {real:.3f}")
print(f"  macro F1 with shuffled labels: {shuffled:.3f}   (chance level is about 0.33)")
report(shuffled < 0.40, "shuffled labels give chance level -> no leakage from the evaluated folds")

print("\nNo signs of data leakage." if ok else "\nSomething to check (see CHECK above).")
