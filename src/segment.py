"""K-Means on purchasing behaviour (log-scaled, standardised)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from config import OUT, FIG, SEED

COLS = ["recency_days", "frequency", "monetary", "avg_order_value", "discount_share"]

def matrix(df):
    x = df[COLS].copy()
    x[COLS[:4]] = np.log1p(x[COLS[:4]])
    return StandardScaler().fit_transform(x)

def diagnostics(x):
    rows = []
    rng = np.random.default_rng(SEED)
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=SEED).fit(x)
        ari = []
        for s in range(5):   # stability: refit on 80% samples, compare assignments
            i = rng.choice(len(x), int(.8 * len(x)), replace=False)
            ari.append(adjusted_rand_score(km.labels_, KMeans(k, n_init=5, random_state=s).fit(x[i]).predict(x)))
        rows.append((k, km.inertia_, silhouette_score(x, km.labels_), np.mean(ari)))
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette", "stability_ari"])

def name_clusters(med, overall):
    """Name each cluster from its own median profile: activity first, then behaviour."""
    names = {}
    for k, r in med.iterrows():
        if r.recency_days > 180:
            if r.avg_order_value > overall.avg_order_value: name = "Dormant big-basket"
            elif r.discount_share > .5: name = "Lapsed deal seekers"
            else: name = "Lapsed low-basket"
        else:
            if r.discount_share > .5: name = "Active deal seekers"
            elif r.monetary > overall.monetary: name = "Loyal high-value"
            else: name = "Active light buyers"
        while name in names.values(): name += " II"
        names[k] = name
    return names


def run(df):
    x = matrix(df)
    diag = diagnostics(x)
    # Business constraint: 3 to 6 segments is what a marketing team can run separately
    usable = diag[diag.k.between(3, 6) & (diag.stability_ari > .9)]
    k = int(usable.loc[usable.silhouette.idxmax(), "k"])
    labels = KMeans(k, n_init=20, random_state=SEED).fit_predict(x)
    med = df.assign(c=labels).groupby("c")[COLS].median()
    seg = pd.Series(labels, index=df.index).map(name_clusters(med, df[COLS].median()))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    for a, col, title in zip(ax, ["inertia", "silhouette", "stability_ari"], ["Elbow (inertia)", "Silhouette", "Stability (ARI)"]):
        a.plot(diag.k, diag[col], marker="o"); a.axvline(k, ls="--", c="grey"); a.set_title(title); a.set_xlabel("k")
    fig.tight_layout(); fig.savefig(FIG / "01_choosing_k.png", dpi=140); plt.close(fig)

    prof = df.assign(segment=seg).groupby("segment")[COLS].median()
    fig, a = plt.subplots(figsize=(9, 4))
    sns.heatmap((prof - df[COLS].median()) / df[COLS].std(), annot=prof.round(2), fmt="g", cmap="RdBu_r", center=0, ax=a, cbar_kws={"label": "vs typical customer"})
    a.set_title("Segment medians (colour = difference from typical)"); a.set_ylabel("")
    fig.tight_layout(); fig.savefig(FIG / "02_segment_profiles.png", dpi=140); plt.close(fig)

    xy = PCA(2, random_state=SEED).fit_transform(x)
    fig, a = plt.subplots(figsize=(8, 5.5))
    sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=seg, s=10, alpha=.6, ax=a, palette="colorblind")
    a.set_title("Segments on two principal components"); a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.get_legend().set_title("Segment")
    fig.tight_layout(); fig.savefig(FIG / "03_segment_map.png", dpi=140); plt.close(fig)
    diag.round(3).to_csv(OUT / "k_diagnostics.csv", index=False)
    return seg, diag, k
