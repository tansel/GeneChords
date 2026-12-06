"""Does a better clustering method extract memory from the unsupervised embeddings?

k-means (convex, linear) may fail where the structure is non-convex / not linearly separable, even if a
UMAP of the embedding looks split. We sweep many clustering methods -- k-means, GMM, spectral, Ward,
Leiden, HDBSCAN, and k-means on the 2D UMAP -- applied IDENTICALLY to scanpy PCA, DeepMapper VAE, and
DeepMapper AE embeddings, and score each against the sorted labels (ARI). If a graph/kernel/density
method lifts DeepMapper to >= scanpy, the signal is extractable (just not by k-means); if every method
stays low, the UMAP separation was an artefact.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 conda run -n deepmapper python bench/unsupervised_clustering_sweep.py
Out: results/attribution_de/unsup_clustering_sweep.json
"""
from __future__ import annotations
import os, sys, json, time, warnings
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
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


def umap2(Z):
    import umap
    return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z)


def leiden_ari(Z, y, res=0.5):
    import scanpy as sc
    from anndata import AnnData
    a = AnnData(X=np.asarray(Z, np.float32)); a.obsm["X_emb"] = np.asarray(Z, np.float32)
    sc.pp.neighbors(a, use_rep="X_emb", n_neighbors=15)
    sc.tl.leiden(a, resolution=res, flavor="igraph", n_iterations=2, directed=False, random_state=0)
    return float(ARI(y, a.obs["leiden"].astype("category").cat.codes.to_numpy()))


def hdbscan_ari(Z, y):
    try:
        from sklearn.cluster import HDBSCAN
        c = HDBSCAN(min_cluster_size=50).fit_predict(Z)
    except Exception:
        try:
            import hdbscan
            c = hdbscan.HDBSCAN(min_cluster_size=50).fit_predict(Z)
        except Exception:
            return None
    return float(ARI(y, c))


def sup_auc(Z, y):
    """Supervised probe: does the discriminative direction EXIST in this embedding (even if not a cluster)?"""
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                 scoring="roc_auc").mean())


def sweep(Z, y, U):
    out = {"supervised_logistic_auc": round(sup_auc(Z, y), 3)}
    out["kmeans2"] = float(ARI(y, KMeans(2, n_init=10, random_state=0).fit_predict(Z)))
    out["gmm2"] = float(ARI(y, GaussianMixture(2, covariance_type="full", random_state=0).fit_predict(Z)))
    try:
        out["spectral2"] = float(ARI(y, SpectralClustering(2, affinity="nearest_neighbors",
                                     n_neighbors=15, random_state=0).fit_predict(Z)))
    except Exception as e:
        out["spectral2"] = None
    out["ward2"] = float(ARI(y, AgglomerativeClustering(2, linkage="ward").fit_predict(Z)))
    out["leiden"] = leiden_ari(Z, y)
    out["hdbscan"] = hdbscan_ari(Z, y)
    out["kmeans2_on_umap"] = float(ARI(y, KMeans(2, n_init=10, random_state=0).fit_predict(U)))
    return {k: (round(v, 3) if v is not None else None) for k, v in out.items()}


def main():
    t0 = time.time()
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    y0 = (ds.y == ds.label_names.index("Memory")).astype(int); X0 = np.asarray(ds.X)
    rng = np.random.default_rng(0)
    mem = np.where(y0 == 1)[0]
    rest = np.concatenate([rng.choice(np.where(ds.y == c)[0], len(mem) // 3 + 1, replace=False)
                           for c in range(4) if c != ds.label_names.index("Memory")])
    rest = rng.permutation(rest)[:len(mem)]
    sel = rng.permutation(np.concatenate([mem, rest]))
    X, y = X0[sel], y0[sel]

    # embeddings (same as the head-to-head)
    import scanpy as sc
    from anndata import AnnData
    a = AnnData(X=np.asarray(X, np.float32))
    sc.pp.highly_variable_genes(a, n_top_genes=2000); a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10); a.X = np.nan_to_num(a.X); sc.tl.pca(a, n_comps=50)
    P = a.obsm["X_pca"]
    cfg = DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3)
    Zvae = embed_unsupervised(X, cfg, beta=1.0, seed=0, mode="vae")
    Zae = embed_unsupervised(X, cfg, seed=0, mode="ae")
    print(f"embeddings ready ({time.time()-t0:.0f}s); sweeping clustering...", flush=True)

    res = {"task": "cd4_memory_vs_rest", "embeddings": {}}
    for name, Z in [("scanpy_PCA", P), ("deepmapper_VAE", Zvae), ("deepmapper_AE", Zae)]:
        res["embeddings"][name] = sweep(Z, y, umap2(Z))
        print(f"  {name}: {res['embeddings'][name]}", flush=True)

    # best method per embedding, and whether DeepMapper reaches scanpy
    def best(d): return max((v for k, v in d.items() if v is not None and k != "supervised_logistic_auc"), default=0.0)
    sp_best = best(res["embeddings"]["scanpy_PCA"])
    dm_best = max(best(res["embeddings"]["deepmapper_VAE"]), best(res["embeddings"]["deepmapper_AE"]))
    res["verdict"] = {"scanpy_best_ari": round(sp_best, 3), "deepmapper_best_ari": round(dm_best, 3),
                      "deepmapper_extractable_to_scanpy_level": bool(dm_best >= sp_best)}
    json.dump(res, open(f"{OUT}/unsup_clustering_sweep.json", "w"), indent=2)
    print(f"\nBEST: scanpy {sp_best:.3f} | DeepMapper {dm_best:.3f} -> "
          f"{'EXTRACTABLE' if dm_best >= sp_best else 'still below scanpy'} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
