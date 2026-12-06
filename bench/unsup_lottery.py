"""Test three ideas for pulling memory out of the unsupervised VAE latent WITHOUT cheating with labels:
 (1) lottery: run the VAE over many seeds; does selecting the run with the best LABEL-FREE score
     (GMM silhouette) also give the best memory-ARI? (vs the oracle = best-by-ARI).
 (2) label-free 2D-projection search: among all C(d,2) latent planes, do the most naturally-clustered
     ones (highest silhouette, NO labels) coincide with memory? correlation(silhouette, memory-ARI).
 (3) tiny bottleneck: does a 4-dim latent cluster memory any better than 32-dim?

If (1) or (2) works, unsupervised recovery is real. If silhouette does not track memory-ARI, no label-free
criterion points at memory -> confirms the information-theoretic wall.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 conda run --no-capture-output -n deepmapper \
     python bench/unsup_lottery.py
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

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(8))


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
    cfg = DeepMapperConfig(epochs=40, batch_size=64, lr=1e-3)
    print(f"balanced {len(y)} cells ({time.time()-t0:.0f}s)", flush=True)
    res = {"task": "cd4_memory_vs_rest", "seeds": SEEDS}

    # (1) + (3): lottery over seeds, latent 32 and 4
    for ld in (32, 4):
        rows = []
        Z32_best = None; best_ari = -1
        for s in SEEDS:
            Z = embed_unsupervised(X, cfg, beta=1.0, seed=s, mode="vae", latent_dim=ld)
            lab = gmm_labels(Z)
            sil = float(silhouette_score(Z, lab)) if len(set(lab)) > 1 else -1.0   # LABEL-FREE quality
            ari = float(ARI(y, lab))                                              # uses labels (eval only)
            rows.append({"seed": s, "silhouette": round(sil, 3), "memory_ari": round(ari, 3)})
            if ld == 32 and ari > best_ari:
                best_ari, Z32_best = ari, Z
            print(f"  latent{ld} seed {s}: silhouette={sil:.3f}  memory_ARI={ari:.3f} ({time.time()-t0:.0f}s)", flush=True)
        sils = np.array([r["silhouette"] for r in rows]); aris = np.array([r["memory_ari"] for r in rows])
        pick_by_sil = rows[int(sils.argmax())]["memory_ari"]      # what label-free selection would pick
        oracle = float(aris.max())                                # best possible (cheating, by labels)
        rho = float(spearmanr(sils, aris)[0])
        res[f"lottery_latent{ld}"] = {"runs": rows, "spearman_silhouette_vs_ari": round(rho, 3),
                                      "ari_if_pick_best_silhouette": round(pick_by_sil, 3),
                                      "oracle_best_ari": round(oracle, 3)}
        print(f"  -> latent{ld}: spearman(sil,ari)={rho:.2f} | pick-by-silhouette ARI={pick_by_sil:.3f} "
              f"vs oracle {oracle:.3f}", flush=True)

    # (2): label-free 2D-projection search on the best 32-d latent
    d = Z32_best.shape[1]
    pj = []
    for i, j in itertools.combinations(range(d), 2):
        P = Z32_best[:, [i, j]]; lab = gmm_labels(P)
        sil = float(silhouette_score(P, lab)) if len(set(lab)) > 1 else -1.0
        pj.append((i, j, sil, float(ARI(y, lab))))
    pj = np.array([(s, a) for _i, _j, s, a in pj])
    sil_arr, ari_arr = pj[:, 0], pj[:, 1]
    best_sil_idx = int(sil_arr.argmax()); best_ari_idx = int(ari_arr.argmax())
    res["projection_search"] = {
        "n_planes": len(pj),
        "spearman_silhouette_vs_ari": round(float(spearmanr(sil_arr, ari_arr)[0]), 3),
        "most_clustered_plane_memory_ari": round(float(ari_arr[best_sil_idx]), 3),  # label-free pick
        "best_memory_plane_ari": round(float(ari_arr[best_ari_idx]), 3),            # cheating pick
        "best_memory_plane_silhouette": round(float(sil_arr[best_ari_idx]), 3)}
    print(f"  -> 2D search: spearman(sil,ari)={res['projection_search']['spearman_silhouette_vs_ari']} | "
          f"most-clustered plane memory-ARI={res['projection_search']['most_clustered_plane_memory_ari']} | "
          f"best memory plane ARI={res['projection_search']['best_memory_plane_ari']}", flush=True)

    json.dump(res, open(f"{OUT}/unsup_lottery.json", "w"), indent=2)
    print(f"done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
