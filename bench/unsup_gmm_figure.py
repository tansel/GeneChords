"""Distribution images for the unsupervised result: each embedding's UMAP coloured by (i) true label,
(ii) GMM clusters (the covariance-aware method that recovers memory), (iii) k-means (the convex method
that fails). Shows visually that GMM on the DeepMapper latent matches the true memory/rest split where
k-means cannot, and where scanpy's GMM fails.

Run after the heavy runs finish (it retrains seed-0 embeddings):
  PYTORCH_ENABLE_MPS_FALLBACK=1 conda run -n deepmapper python bench/unsup_gmm_figure.py
Out: Handover/figures/unsup_gmm_clustering.{png,pdf,svg}
"""
from __future__ import annotations
import os, sys, warnings
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ARI
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig
from pydeepmapper.unsupervised import embed_unsupervised

FIGS = "Handover/figures"
sns.set_theme(context="paper", style="ticks", font_scale=1.0)
ORANGE, GREY = "#E69F00", "#9A9A9A"


def umap2(Z):
    import umap
    return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z)


def align(pred, y):
    """Relabel a 2-cluster prediction to best match the true label (for consistent colours)."""
    if ((pred == y).mean()) >= 0.5:
        return pred
    return 1 - pred


def main():
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    y0 = (ds.y == ds.label_names.index("Memory")).astype(int); X0 = np.asarray(ds.X)
    rng = np.random.default_rng(0)
    mem = np.where(y0 == 1)[0]
    rest = np.concatenate([rng.choice(np.where(ds.y == c)[0], len(mem) // 3 + 1, replace=False)
                           for c in range(4) if c != ds.label_names.index("Memory")])
    rest = rng.permutation(rest)[:len(mem)]
    sel = rng.permutation(np.concatenate([mem, rest])); X, y = X0[sel], y0[sel]

    import scanpy as sc
    from anndata import AnnData
    a = AnnData(X=np.asarray(X, np.float32)); sc.pp.highly_variable_genes(a, n_top_genes=2000)
    a = a[:, a.var.highly_variable].copy(); sc.pp.scale(a, max_value=10); a.X = np.nan_to_num(a.X)
    sc.tl.pca(a, n_comps=50); P = a.obsm["X_pca"]
    cfg = DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3)
    Zv = embed_unsupervised(X, cfg, beta=1.0, seed=0, mode="vae")
    Za = embed_unsupervised(X, cfg, seed=0, mode="ae")
    embeds = [("scanpy PCA", P), ("DeepMapper VAE", Zv), ("DeepMapper AE", Za)]

    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for r, (name, Z) in enumerate(embeds):
        U = umap2(Z)
        gm = GaussianMixture(2, covariance_type="full", n_init=5, random_state=0).fit_predict(Z)
        km = KMeans(2, n_init=10, random_state=0).fit_predict(Z)
        cols = [("true label", y, None),
                ("GMM", align(gm, y), ARI(y, gm)),
                ("k-means", align(km, y), ARI(y, km))]
        for c, (cname, lab, ari) in enumerate(cols):
            ax = axes[r, c]
            for v, col, nm in [(0, GREY, "rest"), (1, ORANGE, "memory")]:
                m = lab == v
                ax.scatter(U[m, 0], U[m, 1], s=5, alpha=0.5, color=col, label=nm, edgecolors="none")
            ax.set_xticks([]); ax.set_yticks([])
            t = f"{name}\n{cname}" if c == 0 else f"{cname}  (ARI {ari:.2f})"
            ax.set_title(t, fontsize=10)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8, markerscale=2, loc="best")
    fig.suptitle("Unsupervised embeddings (UMAP): true memory/rest vs GMM vs k-means clusters", y=1.0)
    sns.despine(fig=fig); fig.tight_layout()
    for e in (".png", ".pdf", ".svg"):
        fig.savefig(os.path.join(FIGS, "unsup_gmm_clustering" + e), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote unsup_gmm_clustering.{png,pdf,svg}")


if __name__ == "__main__":
    main()
