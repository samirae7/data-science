import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("CTG_cleaned_V1.csv")
counts = df["NSP"].value_counts().sort_index()          # 1 = normal, 2 = suspect, 3 = pathologic
labels = ["Normal", "Suspect", "Pathologic"]
colors = ["#0072B2", "#E69F00", "#D55E00"]               # colorblind-safe

fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(labels, counts.values, color=colors)
for b, n in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, n + 20,
            f"{n} ({n / counts.sum():.0%})", ha="center", fontsize=9)
ax.set_ylabel("Number of segments")
ax.set_ylim(0, counts.max() * 1.15)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=300)