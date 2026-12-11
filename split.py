import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
CSV_PATH = "CTG_cleaned_V1.csv"

# 1. Daten laden
df = pd.read_csv(CSV_PATH)

# 2. Features, Zielvariable und Gruppen (Aufnahme) trennen
FEATURES = ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV",
            "MLTV", "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean",
            "Median", "Variance", "Tendency"]
X = df[FEATURES]
y = df["NSP"].astype(int)
groups = df["FileName"]          # one recording (pregnancy) = several segments = one group

# 3. Gruppierter, stratifizierter Split: alle Segmente einer Aufnahme landen entweder im
#    Training ODER im Test (sonst kennt das Modell Testfaelle teilweise schon = Leakage).
#    Eine von 5 Gruppen-Folds wird das Testset -> ungefaehr 80/20 (nicht exakt, weil ganze
#    Aufnahmen verschoben werden).
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(sgkf.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train, groups_test = groups.iloc[train_idx], groups.iloc[test_idx]

# 4. Kontrolle: Groesse, Aufnahmen, keine Aufnahme in beiden Sets, Klassenverteilung
print(f"\nTrain: {len(X_train)} rows ({len(X_train)/len(X)*100:.1f}%), "
      f"{groups_train.nunique()} recordings")
print(f"Test:  {len(X_test)} rows ({len(X_test)/len(X)*100:.1f}%), "
      f"{groups_test.nunique()} recordings")
overlap = set(groups_train) & set(groups_test)
print(f"Recordings in both train and test: {len(overlap)} (must be 0)\n")
assert not overlap, "a recording is in train AND test"

print("-" * 70)
print("Class Balance")
print("-" * 70 + "\n")
print(f"Train:\n{y_train.value_counts(normalize=True).sort_index().round(3)}")
print(f"\nTest:\n{y_test.value_counts(normalize=True).sort_index().round(3)}\n")

# 5. Speichern (FileName mit, damit die Gruppen nachvollziehbar sind)
train = X_train.assign(NSP=y_train, FileName=groups_train)
test = X_test.assign(NSP=y_test, FileName=groups_test)
train.to_csv("train.csv", index=False)
test.to_csv("test.csv", index=False)
