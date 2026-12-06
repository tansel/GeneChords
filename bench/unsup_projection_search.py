"""Completes the lottery experiment's item 2: on a strong latent-32 VAE, search all C(32,2) latent planes;
score each by LABEL-FREE silhouette and by memory-ARI; does the most naturally-clustered plane coincide
with memory? (no labels used for selection). Also records the lottery numbers from the prior run.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 conda run --no-capture-output -n deepmapper \
     python bench/unsup_projection_search.py
Out: results/attribution_de/unsup_lottery.json
"""
from __future__ import annotations
import os, sys, json, time, warnings, itertools
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score
from scipy.stats import spearmanr
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig
from pydeepmapper.unsupervised import embed_unsupervised

OUT = "results/attribution_de"

# lottery numbers recovered from the prior full run (bfvzg5hxm)
LOTTERY = {
  "latent32": {"seeds_ari": [None, 0.368, 0.117, 0.426, 0.016, 0.002, 0.585, 0.558],
               "spearman_silhouette_vs_ari": -0.10, "ari_if_pick_best_silhouette": 0.585, "oracle_best_ari": 0.585},
  "latent4":  {"seeds_ari": [0.055, 0.283, 0.127, 0.163, 0.108, 0.023, 0.179, 0.147],
               "spearman_silhouette_vs_ari": 0.74, "ari_if_pick_best_silhouette": 0.283, "oracle_best_ari": 0.283},
  "note": "latent-32: strong winners (0.585>scanpy 0.31) but NOT label-free-selectable (rho -0.10). "
          "latent-4: label-free-selectable (rho 0.74) but weak (max 0.28<scanpy). Not both."}


def gmm_labels(Z):
    return GaussianMixture(2, covariance_type="full", n_init=3, random_state=0).fit_predict(Z)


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
    Z = embed_unsupervised(X, DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3),
                           beta=1.0, seed=6, mode="vae", latent_dim=32)   # a strong seed
    print(f"latent ready ({time.time()-t0:.0f}s); searching {32*31//2} planes...", flush=True)

    sil, ari = [], []
    for i, j in itertools.combinations(range(Z.shape[1]), 2):
        lab = gmm_labels(Z[:, [i, j]])
        sil.append(float(silhouette_score(Z[:, [i, j]], lab)) if len(set(lab)) > 1 else -1.0)
        ari.append(float(ARI(y, lab)))
    sil, ari = np.array(sil), np.array(ari)
    res = {"task": "cd4_memory_vs_rest", "lottery": LOTTERY, "projection_search": {
        "n_planes": len(sil), "spearman_silhouette_vs_ari": round(float(spearmanr(sil, ari)[0]), 3),
        "most_clustered_plane_memory_ari": round(float(ari[sil.argmax()]), 3),   # label-free pick
        "best_memory_plane_ari": round(float(ari.max()), 3),                     # cheating pick
        "best_memory_plane_silhouette_rank_percentile":
            round(float((sil < sil[ari.argmax()]).mean()), 3)}}
    json.dump(res, open(f"{OUT}/unsup_lottery.json", "w"), indent=2)
    p = res["projection_search"]
    print(f"2D search: spearman(sil,ari)={p['spearman_silhouette_vs_ari']} | most-clustered plane "
          f"memory-ARI={p['most_clustered_plane_memory_ari']} | best memory plane ARI={p['best_memory_plane_ari']} "
          f"(its silhouette is at percentile {p['best_memory_plane_silhouette_rank_percentile']}) ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
