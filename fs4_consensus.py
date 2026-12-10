"""Step 4: consensus ranking across the three method families.
Rank per family: filter = mutual information, embedded = permutation importance,
wrapper = sequential forward selection (SFS). All three work with every model, so every
model gets exactly the same consensus (3 methods).
Gini importance (random forest only) is reported for comparison but NOT used in the consensus."""
import pandas as pd
import matplotlib.pyplot as plt
from config import TOP_N, RESULTS

METHOD_RANKS = ["rank_mi", "rank_perm", "rank_sfs"]


def consensus_ranking(mi, rf, sfs, top_n=TOP_N):
    """Mean rank over the three families. Returns a DataFrame sorted by consensus_rank."""
    c = pd.DataFrame({
        "rank_mi": mi["rank_mi"],
        "rank_gini": rf["rank_gini"],          # comparison only (NaN for models without Gini)
        "rank_perm": rf["rank_perm"],
        "rank_sfs": sfs["rank_sfs"],
    })
    if c[METHOD_RANKS].isna().any().any():   # a feature missing in one method would get fewer votes
        raise ValueError(f"Feature sets differ between methods:\n{c[c[METHOD_RANKS].isna().any(axis=1)]}")

    c["consensus_score"] = c[METHOD_RANKS].mean(axis=1)
    c["top_in_methods"] = (c[METHOD_RANKS] <= top_n).sum(axis=1)
    # ties: more top-n placements first; equal scores get the same rank (1, 2, 2, 4, ...)
    c = c.sort_values(["consensus_score", "top_in_methods"], ascending=[True, False])
    c["consensus_rank"] = c["consensus_score"].rank(method="min").astype(int)
    c.index.name = "feature"
    return c


def kendall_w(c, cols=METHOD_RANKS):
    """Kendall's W: agreement of the methods' rankings (0 = none, 1 = identical)."""
    R = c[cols].to_numpy(dtype=float)
    n, m = R.shape                                  # n features, m methods
    S = ((R.sum(axis=1) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def plot_consensus(c, path, title="Feature rank per method"):
    """Heatmap of the ranks per method + consensus (Gini only if available, comparison only)."""
    cols = ["rank_mi", "rank_perm", "rank_sfs", "consensus_rank"]
    labels = ["MI\n(filter)", "Permutation\n(embedded)", "SFS\n(wrapper)", "Consensus"]
    if c["rank_gini"].notna().all():
        cols.append("rank_gini"); labels.append("Gini\n(comparison only)")
    show = c[cols]
    plt.figure(figsize=(1.4 * len(cols) + 2, 9))
    plt.imshow(show, cmap="viridis_r", aspect="auto")
    plt.xticks(range(show.shape[1]), labels)
    plt.yticks(range(len(show)), show.index)
    for i in range(show.shape[0]):
        for j in range(show.shape[1]):
            v = show.iloc[i, j]
            plt.text(j, i, f"{v:g}", ha="center", va="center",
                     color="white" if v > 10 else "black", fontsize=8)
    plt.colorbar(label="Rank (1 = most important)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run():
    """Step 4: consensus ranking + heatmap. Needs the CSVs of steps 1–3."""
    mi = pd.read_csv(RESULTS / "fs1_mutual_information.csv", index_col="feature")   # step 1
    rf = pd.read_csv(RESULTS / "fs2_rf_importance.csv", index_col="feature")        # step 2
    sfs = pd.read_csv(RESULTS / "fs3_sfs.csv", index_col="feature")                 # step 3
    c = consensus_ranking(mi, rf, sfs)
    c.to_csv(RESULTS / "fs4_consensus.csv")                                          # -> step 5
    print(f"Consensus ranking (top_in_methods = in how many of the 3 families in the top {TOP_N}):")
    print(c.round(2).to_string())
    print(f"\nIn the top {TOP_N} of all 3 families: {list(c.index[c.top_in_methods == 3])}")
    print(f"Kendall's W (agreement of the 3 methods): {kendall_w(c):.2f}")
    print("Pairwise Spearman correlation of the rankings:")
    print(c[METHOD_RANKS].corr(method="spearman").round(2).to_string())

    plot_consensus(c, RESULTS / "fs4_consensus.png")

if __name__ == "__main__":
    run()
