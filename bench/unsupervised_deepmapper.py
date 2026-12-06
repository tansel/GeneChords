"""Unsupervised DeepMapper vs unsupervised scanpy, head-to-head, on CD4 memory-vs-rest.

The fair test: with NO labels, does keeping every feature (imagify -> conv encoder-decoder -> latent)
recover the memory structure that scanpy's HVG -> PCA loses? All embeddings are clustered the same way
(k-means, k=2) and scored against the sorted labels by adjusted Rand index. We test both a VAE and a
plain autoencoder (to check the whole reconstruction-driven family), and draw the embedding
distributions (UMAP) for DeepMapper vs scanpy so the separation can be seen directly.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 conda run -n deepmapper python bench/unsupervised_deepmapper.py
Out: results/attribution_de/unsupervised_cd4_memory.json + unsup_embedding_umap.{png,pdf,svg}
"""
from __future__ import annotations
import os, sys, json, time, warnings
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig
from pydeepmapper.unsupervised import embed_unsupervised

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
FIGS = "Handover/figures"
sns.set_theme(context="paper", style="ticks", font_scale=1.1)
ORANGE, GREY = "#E69F00", "#9A9A9A"


def km2(Z, y):
    c = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Z)
    return float(adjusted_rand_score(y, c)), float(normalized_mutual_info_score(y, c))


def umap2(Z):
    import umap
    return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z)


def scanpy_embed(X, y):
    import scanpy as sc
    from anndata import AnnData
    a = AnnData(X=np.asarray(X, np.float32))
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10); a.X = np.nan_to_num(a.X)
    sc.tl.pca(a, n_comps=50)
    P = a.obsm["X_pca"]
    sc.pp.neighbors(a, use_rep="X_pca")
    sc.tl.leiden(a, flavor="igraph", n_iterations=2, directed=False, random_state=0)
    cl = a.obs["leiden"].astype("category").cat.codes.to_numpy()
    ari_k, nmi_k = km2(P, y)
    return P, {"pca_kmeans2_ari": round(ari_k, 3), "pca_kmeans2_nmi": round(nmi_k, 3),
               "leiden_ari": round(float(adjusted_rand_score(y, cl)), 3)}


def main():
    t0 = time.time()
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    y0 = (ds.y == ds.label_names.index("Memory")).astype(int)
    X0 = np.asarray(ds.X)
    rng = np.random.default_rng(0)
    mem = np.where(y0 == 1)[0]
    rest = np.concatenate([rng.choice(np.where(ds.y == c)[0], len(mem) // 3 + 1, replace=False)
                           for c in range(4) if c != ds.label_names.index("Memory")])
    rest = rng.permutation(rest)[:len(mem)]
    sel = rng.permutation(np.concatenate([mem, rest]))
    X, y = X0[sel], y0[sel]
    print(f"balanced {len(y)} cells; memory={int(y.sum())}", flush=True)

    P, sp = scanpy_embed(X, y)
    cfg = DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3)
    Zvae = embed_unsupervised(X, cfg, beta=1.0, seed=0, mode="vae")
    Zae = embed_unsupervised(X, cfg, seed=0, mode="ae")
    vae_ari, vae_nmi = km2(Zvae, y)
    ae_ari, ae_nmi = km2(Zae, y)
    print(f"scanpy PCA+kmeans2 ARI={sp['pca_kmeans2_ari']} | VAE ARI={vae_ari:.3f} | AE ARI={ae_ari:.3f}", flush=True)

    res = {"task": "cd4_memory_vs_rest", "n_cells": int(len(y)), "scanpy": sp,
           "deepmapper": {"vae_kmeans2_ari": round(vae_ari, 3), "vae_nmi": round(vae_nmi, 3),
                          "ae_kmeans2_ari": round(ae_ari, 3), "ae_nmi": round(ae_nmi, 3)}}
    best = max(vae_ari, ae_ari)
    res["verdict"] = {"deepmapper_best_ari": round(best, 3), "scanpy_ari": sp["pca_kmeans2_ari"],
                      "deepmapper_head_on_or_better": bool(best >= sp["pca_kmeans2_ari"])}

    # --- embedding distribution figure: scanpy vs DeepMapper (UMAP, coloured by true label) ---
    panels = [("scanpy PCA", P, sp["pca_kmeans2_ari"]),
              ("DeepMapper VAE latent", Zvae, vae_ari),
              ("DeepMapper AE latent", Zae, ae_ari)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, (name, Z, ari) in zip(axes, panels):
        U = umap2(Z)
        for lab, col, nm in [(0, GREY, "rest"), (1, ORANGE, "memory")]:
            m = y == lab
            ax.scatter(U[m, 0], U[m, 1], s=6, alpha=0.5, color=col, label=nm, edgecolors="none")
        ax.set_title(f"{name}\nmemory-vs-rest ARI = {ari:.2f}"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    axes[0].legend(frameon=False, fontsize=8, markerscale=2, loc="best")
    fig.suptitle("Unsupervised embeddings, coloured by true label (no labels used to fit)", y=1.02)
    sns.despine(fig=fig); fig.tight_layout()
    for e in (".png", ".pdf", ".svg"):
        fig.savefig(os.path.join(FIGS, "unsup_embedding_umap" + e), dpi=300, bbox_inches="tight")
    plt.close(fig)

    json.dump(res, open(f"{OUT}/unsupervised_cd4_memory.json", "w"), indent=2)
    print(f"VERDICT: DeepMapper best {best:.3f} vs scanpy {sp['pca_kmeans2_ari']} -> "
          f"{'USE' if res['verdict']['deepmapper_head_on_or_better'] else 'DO NOT USE'}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    print("wrote unsup_embedding_umap.{png,pdf,svg}", flush=True)


if __name__ == "__main__":
    main()
