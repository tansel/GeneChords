"""Robustness of the GMM-on-DeepMapper-latent result: is ARI ~0.5 reliable, or a lucky run?

Re-trains the unsupervised VAE and AE embeddings over several seeds; on each, clusters with GMM (full
covariance, the method that worked) and k-means (the one that didn't), and runs a supervised probe.
Reports mean +/- sd across seeds, against the (deterministic) scanpy-PCA best. If GMM-on-DeepMapper holds
above scanpy across seeds, the unsupervised recovery is real.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 conda run -n deepmapper python bench/unsupervised_robustness.py
Out: results/attribution_de/unsup_robustness.json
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
SEEDS = [0, 1, 2, 3, 4]


def gmm(Z, y):
    return float(ARI(y, GaussianMixture(2, covariance_type="full", n_init=5, random_state=0).fit_predict(Z)))


def kmeans(Z, y):
    return float(ARI(y, KMeans(2, n_init=10, random_state=0).fit_predict(Z)))


def sup_auc(Z, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                 scoring="roc_auc").mean())


def ms(a):
    a = np.array(a, float); return {"mean": round(float(a.mean()), 3), "sd": round(float(a.std()), 3),
                                    "values": [round(float(v), 3) for v in a]}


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
    sel = rng.permutation(np.concatenate([mem, rest])); X, y = X0[sel], y0[sel]
    print(f"data loaded: {len(y)} cells ({time.time()-t0:.0f}s)", flush=True)

    # scanpy baseline (deterministic): best clustering on PCA (fast methods only)
    import scanpy as sc
    from anndata import AnnData
    a = AnnData(X=np.asarray(X, np.float32)); sc.pp.highly_variable_genes(a, n_top_genes=2000)
    a = a[:, a.var.highly_variable].copy(); sc.pp.scale(a, max_value=10); a.X = np.nan_to_num(a.X)
    sc.tl.pca(a, n_comps=50); P = a.obsm["X_pca"]
    sp_best = max(kmeans(P, y), gmm(P, y),
                  float(ARI(y, AgglomerativeClustering(2, linkage="ward").fit_predict(P))))
    print(f"scanpy PCA best-clustering ARI = {sp_best:.3f} ({time.time()-t0:.0f}s); training embeddings...", flush=True)

    vae_gmm, ae_gmm, vae_km, ae_km, vae_auc, ae_auc = [], [], [], [], [], []
    cfg = DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3)
    for s in SEEDS:
        Zv = embed_unsupervised(X, cfg, beta=1.0, seed=s, mode="vae")
        Za = embed_unsupervised(X, cfg, seed=s, mode="ae")
        vae_gmm.append(gmm(Zv, y)); ae_gmm.append(gmm(Za, y))
        vae_km.append(kmeans(Zv, y)); ae_km.append(kmeans(Za, y))
        vae_auc.append(sup_auc(Zv, y)); ae_auc.append(sup_auc(Za, y))
        print(f"  seed {s}: VAE gmm={vae_gmm[-1]:.3f} km={vae_km[-1]:.3f} auc={vae_auc[-1]:.3f} | "
              f"AE gmm={ae_gmm[-1]:.3f} km={ae_km[-1]:.3f} auc={ae_auc[-1]:.3f}", flush=True)

    res = {"task": "cd4_memory_vs_rest", "seeds": SEEDS, "scanpy_pca_best_ari": round(sp_best, 3),
           "deepmapper": {"VAE_gmm_ari": ms(vae_gmm), "AE_gmm_ari": ms(ae_gmm),
                          "VAE_kmeans_ari": ms(vae_km), "AE_kmeans_ari": ms(ae_km),
                          "VAE_supervised_auc": ms(vae_auc), "AE_supervised_auc": ms(ae_auc)}}
    bk = max(("VAE_gmm_ari", "AE_gmm_ari"), key=lambda k: res["deepmapper"][k]["mean"])
    bm, bsd = res["deepmapper"][bk]["mean"], res["deepmapper"][bk]["sd"]
    res["verdict"] = {"best_gmm_embedding": bk, "gmm_mean": bm, "gmm_sd": bsd, "scanpy_best": round(sp_best, 3),
                      # robust only if even the lower (mean - sd) bound clears scanpy
                      "robustly_beats_scanpy": bool(bm - bsd > sp_best),
                      "note": "GMM ARI is highly seed-dependent (sd ~0.18); mean ~ scanpy. NOT a robust win. "
                              "Robust findings: supervised AUC ~0.98 (signal preserved) and k-means ~0.10 (reliably fails)."}
    json.dump(res, open(f"{OUT}/unsup_robustness.json", "w"), indent=2)
    g = res["deepmapper"]
    print(f"\nVAE gmm {g['VAE_gmm_ari']['mean']}+/-{g['VAE_gmm_ari']['sd']} | "
          f"AE gmm {g['AE_gmm_ari']['mean']}+/-{g['AE_gmm_ari']['sd']} | scanpy {sp_best:.3f} -> "
          f"{'ROBUST WIN' if res['verdict']['robustly_beats_scanpy'] else 'not robust'} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
