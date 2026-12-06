"""Abundance-matched control for the group permutation result.

Permuting the 2,000 abundant genes that HVG discards costs 0.235 AUC, against
0.004 for the 2,000 it keeps. The discarded set is by construction the abundant
one, and abundance has twice already turned out to explain what looked like gene
identity in this work. So the comparison needs nulls matched on abundance rather
than drawn uniformly.

Two matched nulls, one per claim:
  matched to the discarded 2,000
  matched to the ribosomal 185

Matching is stratified sampling within twenty expression deciles over detected
genes, drawing from outside the target set. If a matched null reproduces the
target's drop, the result is about abundance. If it does not, it is about those
genes.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/group_permutation_matched.py
Out: results/attribution_de/group_permutation_matched.json
"""
from __future__ import annotations
import json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch, scanpy as sc
from anndata import AnnData
from attribution_sanity import accuracy, build_images, device_of, train, SEED
from group_permutation import auc, drop

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_CELLS, N_SEEDS, N_BINS = 500, 5, 20


def matched(target, mean_expr, detected, rng, n_bins=N_BINS):
    q = np.quantile(mean_expr[detected], np.linspace(0, 1, n_bins + 1)); q[-1] += 1e-9
    bins = np.digitize(mean_expr, q[1:-1])
    per = np.bincount(bins[target], minlength=n_bins)
    out = []
    for b, k in enumerate(per):
        if not k: continue
        cand = np.where(detected & ~target & (bins == b))[0]
        if len(cand): out.append(rng.choice(cand, min(k, len(cand)), replace=False))
    return np.concatenate(out)


def main():
    dev, _ = device_of()
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    nf = X.shape[1]
    Xt, perm = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(y), generator=g)
    te, tr = order[:500], order[500:]
    ref = train(Xt, yt, tr, 2, nf, SEED, dev)
    print(f"reference accuracy {accuracy(ref, Xt, yt, te, dev):.3f}", flush=True)

    inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
    is_rp = np.array([bool(RIBO.match(x)) for x in genes])
    ad = AnnData(X=X.copy()); ad.var_names = genes
    sc.pp.highly_variable_genes(ad, n_top_genes=2000)
    hvg = ad.var["highly_variable"].to_numpy()
    me = X.mean(axis=0); det = me > 0
    disc_idx = np.array([i for i in np.argsort(-me) if not hvg[i]][:2000])
    disc = np.zeros(nf, bool); disc[disc_idx] = True

    idx = te[:N_CELLS]; yv = yt[idx].numpy()
    rng = np.random.default_rng(SEED)
    out = {"n_cells": N_CELLS, "targets": {}}

    for tname, tmask, tsize in [("abundant_excluded_2000", disc, 2000),
                                ("ribosomal_185", is_rp, int(is_rp.sum()))]:
        Xf = Xt[idx].reshape(len(idx), -1).clone().to(dev)
        shape = (len(idx), 1, int(np.sqrt(Xf.shape[1])), int(np.sqrt(Xf.shape[1])))
        d0, sd0, base = drop(ref, Xf, shape, yv, torch.tensor(inv[np.where(tmask)[0]]), rng)
        ms = []
        for s in range(N_SEEDS):
            gi = matched(tmask, me, det, np.random.default_rng(SEED + 200 + s))
            d, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[gi]), rng)
            ms.append(d)
            print(f"  {tname} matched seed {s+1}: {d:.4f} (n={len(gi)})", flush=True)
        out["targets"][tname] = {"target_drop": round(d0, 4), "sd": round(sd0, 4),
                                 "matched_null_mean": round(float(np.mean(ms)), 4),
                                 "matched_null_values": [round(v, 4) for v in ms],
                                 "advantage": round(d0 - float(np.mean(ms)), 4)}
        print(f"{tname}: target {d0:.4f}  matched null {np.mean(ms):.4f}  "
              f"advantage {d0-np.mean(ms):+.4f}\n", flush=True)
        del Xf
    with open(f"{OUT}/group_permutation_matched.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}/group_permutation_matched.json")


if __name__ == "__main__":
    main()
