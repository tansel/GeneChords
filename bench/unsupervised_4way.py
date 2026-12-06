"""4-way unsupervised: does the GMM-on-DeepMapper-latent advantage hold for the harder CD4 4-class task
(Helper / Memory / Naive / Treg)? Same protocol as the 2-way robustness, k=4 clustering, ARI vs the 4
labels, across seeds; plus a UMAP distribution figure (true 4 labels vs GMM-4 clusters).

Run after the 2-way robustness confirms a win:
  PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 conda run --no-capture-output -n deepmapper \
      python bench/unsupervised_4way.py
Out: results/attribution_de/unsup_4way.json + Handover/figures/unsup_4way_clustering.{png,pdf,svg}
"""
from __future__ import annotations
import os, sys, json, time, warnings
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig
from pydeepmapper.unsupervised import embed_unsupervised

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
FIGS = "Handover/figures"
sns.set_theme(context="paper", style="ticks", font_scale=1.0)
SEEDS = [0, 1, 2]
K = 4


def gmm(Z, y): return float(ARI(y, GaussianMixture(K, covariance_type="full", n_init=5, random_state=0).fit_predict(Z)))
def kmeans(Z, y): return float(ARI(y, KMeans(K, n_init=10, random_state=0).fit_predict(Z)))
def sup_acc(Z, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())
def ms(a):
    a = np.array(a, float); return {"mean": round(float(a.mean()), 3), "sd": round(float(a.std()), 3),
                                    "values": [round(float(v), 3) for v in a]}


def umap2(Z):
    import umap
    return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z)


def main():
    t0 = time.time()
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    X = np.asarray(ds.X); y = np.asarray(ds.y); names = list(ds.label_names)
    print(f"data loaded: {len(y)} cells, {len(names)} classes {names} ({time.time()-t0:.0f}s)", flush=True)

    import scanpy as sc
    from anndata import AnnData
    a = AnnData(X=np.asarray(X, np.float32)); sc.pp.highly_variable_genes(a, n_top_genes=2000)
    a = a[:, a.var.highly_variable].copy(); sc.pp.scale(a, max_value=10); a.X = np.nan_to_num(a.X)
    sc.tl.pca(a, n_comps=50); P = a.obsm["X_pca"]
    sp_best = max(gmm(P, y), kmeans(P, y), float(ARI(y, AgglomerativeClustering(K, linkage="ward").fit_predict(P))))
    sp_auc = sup_acc(P, y)
    print(f"scanpy PCA: best 4-way ARI={sp_best:.3f}, supervised acc={sp_auc:.3f} ({time.time()-t0:.0f}s)", flush=True)

    vg, ag, vk, ak, va, aa = [], [], [], [], [], []
    Zv0 = Za0 = None
    cfg = DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3)
    for s in SEEDS:
        Zv = embed_unsupervised(X, cfg, beta=1.0, seed=s, mode="vae")
        Za = embed_unsupervised(X, cfg, seed=s, mode="ae")
        if s == 0:
            Zv0, Za0 = Zv, Za
        vg.append(gmm(Zv, y)); ag.append(gmm(Za, y)); vk.append(kmeans(Zv, y)); ak.append(kmeans(Za, y))
        va.append(sup_acc(Zv, y)); aa.append(sup_acc(Za, y))
        print(f"  seed {s}: VAE gmm={vg[-1]:.3f} km={vk[-1]:.3f} acc={va[-1]:.3f} | "
              f"AE gmm={ag[-1]:.3f} km={ak[-1]:.3f} acc={aa[-1]:.3f} ({time.time()-t0:.0f}s)", flush=True)

    res = {"task": "cd4_4way", "classes": names, "seeds": SEEDS,
           "scanpy_pca_best_ari": round(sp_best, 3), "scanpy_supervised_acc": round(sp_auc, 3),
           "deepmapper": {"VAE_gmm_ari": ms(vg), "AE_gmm_ari": ms(ag), "VAE_kmeans_ari": ms(vk),
                          "AE_kmeans_ari": ms(ak), "VAE_supervised_acc": ms(va), "AE_supervised_acc": ms(aa)}}
    best_mean = max(res["deepmapper"]["VAE_gmm_ari"]["mean"], res["deepmapper"]["AE_gmm_ari"]["mean"])
    res["verdict"] = {"deepmapper_gmm_mean": best_mean, "scanpy_best": round(sp_best, 3),
                      "robustly_beats_scanpy": bool(best_mean > sp_best)}
    json.dump(res, open(f"{OUT}/unsup_4way.json", "w"), indent=2)

    # distribution figure (seed 0): true 4 labels vs GMM-4 clusters
    pal = sns.color_palette("colorblind", K)
    embeds = [("scanpy PCA", P), ("DeepMapper VAE", Zv0), ("DeepMapper AE", Za0)]
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 12))
    for r, (nm, Z) in enumerate(embeds):
        U = umap2(Z); g4 = GaussianMixture(K, covariance_type="full", n_init=5, random_state=0).fit_predict(Z)
        for c, (cname, lab) in enumerate([("true label", y), (f"GMM-4 (ARI {ARI(y, g4):.2f})", g4)]):
            ax = axes[r, c]
            for k in range(K):
                m = lab == k
                ax.scatter(U[m, 0], U[m, 1], s=5, alpha=0.5, color=pal[k], edgecolors="none",
                           label=names[k] if c == 0 else None)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{nm}\n{cname}" if c == 0 else cname, fontsize=10)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=7, markerscale=2, loc="best")
    fig.suptitle("Unsupervised 4-way CD4 embeddings (UMAP): true labels vs GMM-4 clusters", y=1.0)
    sns.despine(fig=fig); fig.tight_layout()
    for e in (".png", ".pdf", ".svg"):
        fig.savefig(os.path.join(FIGS, "unsup_4way_clustering" + e), dpi=300, bbox_inches="tight")
    plt.close(fig)

    g = res["deepmapper"]
    print(f"\n4-WAY: VAE gmm {g['VAE_gmm_ari']['mean']}+/-{g['VAE_gmm_ari']['sd']} | "
          f"AE gmm {g['AE_gmm_ari']['mean']}+/-{g['AE_gmm_ari']['sd']} | scanpy {sp_best:.3f} -> "
          f"{'WIN' if res['verdict']['robustly_beats_scanpy'] else 'not above scanpy'} ({time.time()-t0:.0f}s)", flush=True)
    print("wrote unsup_4way_clustering.{png,pdf,svg}", flush=True)


if __name__ == "__main__":
    main()
