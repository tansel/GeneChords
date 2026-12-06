"""How much do two legitimately trained models disagree? The Jaccard noise floor.

Every claim in the architecture result is a comparison of top-K Jaccard between a
control arm and a randomisation arm. That is only readable against the spread of the
control arm itself, which has so far been estimated from two seeds. This trains
N_SEEDS models per backbone on identical data and compares every pair, giving the
ceiling and its spread, and repeats the randomisation arms several times for the floor.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/attribution_noisefloor.py
Out: results/attribution_de/attribution_noisefloor.json
"""
from __future__ import annotations
import json, os, sys, warnings, itertools
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import gc
import numpy as np, torch
from attribution_sanity import build_images, device_of, compare, SEED, TOP_K
from attribution_methods_dense import fit, auc_of, attribute

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("NF_N", 2000))
N_SEEDS = int(os.environ.get("NF_SEEDS", 5))
KINDS = os.environ.get("NF_KINDS", "mlp,cnn").split(",")
JK = f"top{TOP_K}_jaccard"


def main():
    dev, adev = device_of()
    z = np.load("cache/onek1k_sanity_input.npz", allow_pickle=True)
    X, y, genes, donor = z["X"], z["y"].astype(np.int64), z["genes"], z["donor"]
    r0 = np.random.default_rng(SEED)
    if N < len(y):
        sub = np.concatenate([r0.choice(np.where(y == k)[0], N // 2, replace=False)
                              for k in (0, 1)])
        sub.sort(); X, y, donor = X[sub], y[sub], donor[sub]
    nf = X.shape[1]
    r2 = np.random.default_rng(SEED)
    uds = np.array(sorted(set(donor))); r2.shuffle(uds)
    te_d = set(uds[:int(round(0.25 * len(uds)))].tolist())
    iste = np.array([d in te_d for d in donor])
    te = torch.tensor(np.where(iste)[0]); tr = torch.tensor(np.where(~iste)[0])
    Xt, perm = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    idx = te[:128]; mimg = Xt[tr].mean(dim=0, keepdim=True)
    print(f"device {dev}; {len(y)} cells, {nf} genes; {N_SEEDS} seeds per backbone",
          flush=True)

    out = {"n_cells": int(len(y)), "n_seeds": N_SEEDS, "top_k": TOP_K, "backbones": {}}
    for kind in KINDS:
        print(f"\n=== {kind} ===", flush=True)
        aucs, attrs = [], []
        for s in range(N_SEEDS):
            m = fit(kind, Xt, yt, tr, nf, dev, seed=SEED + 500 + s)
            a = auc_of(m, Xt, yt, te, dev)
            A = attribute(m, Xt, yt, idx, perm, nf, adev,
                          "integrated_gradients", "zero", mimg)
            aucs.append(a); attrs.append(A)
            print(f"  seed {s}: AUC {a:.4f}", flush=True)
            del m; gc.collect()
            if dev == 'mps': torch.mps.empty_cache()
        pair_j, pair_r = [], []
        for i, j in itertools.combinations(range(N_SEEDS), 2):
            c = compare(attrs[i], attrs[j]); pair_j.append(c[JK]); pair_r.append(c["spearman"])
        # floor: randomised models, several inits
        floor_j = []
        for s in range(3):
            m = fit(kind, Xt, yt, tr, nf, dev, seed=SEED + 700 + s)
            with torch.no_grad():
                for n_, p_ in m.named_parameters():
                    if p_.dim() > 1: torch.nn.init.kaiming_uniform_(p_, a=5 ** 0.5)
            A = attribute(m, Xt, yt, idx, perm, nf, adev,
                          "integrated_gradients", "zero", mimg)
            floor_j.append(compare(attrs[0], A)[JK]); del m; gc.collect()
            if dev == 'mps': torch.mps.empty_cache()
        out["backbones"][kind] = {
            "auc_mean": round(float(np.mean(aucs)), 4),
            "auc_sd": round(float(np.std(aucs)), 4), "auc_values": [round(a, 4) for a in aucs],
            "ceiling_jaccard_mean": round(float(np.mean(pair_j)), 4),
            "ceiling_jaccard_sd": round(float(np.std(pair_j)), 4),
            "ceiling_jaccard_min": round(float(np.min(pair_j)), 4),
            "ceiling_spearman_mean": round(float(np.mean(pair_r)), 4),
            "floor_jaccard_mean": round(float(np.mean(floor_j)), 4),
            "floor_jaccard_values": [round(v, 4) for v in floor_j],
            "separation": round(float(np.mean(pair_j)) - float(np.mean(floor_j)), 4)}
        o = out["backbones"][kind]
        print(f"  AUC {o['auc_mean']:.4f} sd {o['auc_sd']:.4f}", flush=True)
        print(f"  ceiling Jaccard {o['ceiling_jaccard_mean']:.4f} "
              f"sd {o['ceiling_jaccard_sd']:.4f} min {o['ceiling_jaccard_min']:.4f}", flush=True)
        print(f"  floor   Jaccard {o['floor_jaccard_mean']:.4f}  -> separation "
              f"{o['separation']:+.4f}", flush=True)

    with open(f"{OUT}/attribution_noisefloor.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_noisefloor.json")


if __name__ == "__main__":
    main()
