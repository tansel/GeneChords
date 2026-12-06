"""Group permutation on OneK1K, split on donor, with the backbone that actually works.

The first attempt used the hardcoded `cnn` backbone at 10,000 cells and trained to
exactly the majority baseline, which made every arm uninterpretable. Two things have
changed since: mlp is the default and reaches about 0.95 AUC on this task, and the
training loop no longer copies the image tensor, which was pushing the machine into
swap at 10,000 cells.

Same five gene sets and the same abundance-matched nulls as the Zheng and Hao runs, so
the numbers line up with results/attribution_de/group_permutation{,_matched,_hao}.json.
Every number is scored on cells from donors never fitted on.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/group_permutation_onek1k_mlp.py
Out: results/attribution_de/group_permutation_onek1k_{KIND}.json
"""
from __future__ import annotations
import json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch, scanpy as sc
from anndata import AnnData
from attribution_sanity import build_images, device_of, SEED
from attribution_methods_dense import fit, auc_of
from group_permutation import auc, drop
from group_permutation_matched import matched

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N = int(os.environ.get("GP_N", 10000))
KIND = os.environ.get("GP_KIND", "mlp")
N_CELLS, N_SEEDS, TEST_FRAC = 400, 5, 0.25


def main():
    dev, _ = device_of()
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
    te_d = set(uds[:int(round(TEST_FRAC * len(uds)))].tolist())
    iste = np.array([d in te_d for d in donor])
    te = torch.tensor(np.where(iste)[0]); tr = torch.tensor(np.where(~iste)[0])
    print(f"device {dev}; backbone {KIND}; {len(y)} cells, {nf} genes, "
          f"{len(uds)} donors", flush=True)
    print(f"donor-disjoint: train {len(tr)}, test {len(te)}, donors on both sides "
          f"{len(set(donor[tr.numpy()]) & set(donor[te.numpy()]))}", flush=True)

    Xt, perm = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    ref = fit(KIND, Xt, yt, tr, nf, dev)
    a = auc_of(ref, Xt, yt, te, dev)
    acc_base = float(max(np.bincount(y)) / len(y))
    print(f"reference AUC on unseen donors {a:.4f} (baseline 0.500)", flush=True)
    if a < 0.60:
        print("WARNING: reference near chance; arms would be uninterpretable", flush=True)

    inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
    is_rp = np.array([bool(RIBO.match(x)) for x in genes]); n_rp = int(is_rp.sum())
    ad = AnnData(X=X.copy()); ad.var_names = genes
    sc.pp.highly_variable_genes(ad, n_top_genes=2000)
    hvg = ad.var["highly_variable"].to_numpy()
    me = X.mean(axis=0); det = me > 0
    disc_idx = np.array([i for i in np.argsort(-me) if not hvg[i]][:2000])
    disc = np.zeros(nf, bool); disc[disc_idx] = True
    print(f"{n_rp} ribosomal; {int((is_rp & ~hvg).sum())} outside HVG-2000", flush=True)

    idx = te[:N_CELLS]; yv = yt[idx].numpy()
    Xf = Xt[idx].reshape(len(idx), -1).contiguous().clone().to(dev)
    side = int(np.sqrt(Xf.shape[1]))
    shape = (len(idx), 1, side, side)
    rng = np.random.default_rng(SEED)
    out = {"data": "OneK1K, donor-disjoint, memory vs naive CD4", "backbone": KIND,
           "n_cells": int(len(y)), "n_donors": int(len(uds)),
           "reference_auc": round(a, 4), "sets": {}, "matched": {}}

    print(f"\n{'set':28s} {'n':>6s} {'AUC drop':>10s}")
    for name, gi in [("ribosomal", np.where(is_rp)[0]), ("hvg_2000", np.where(hvg)[0]),
                     ("abundant_excluded_2000", disc_idx),
                     ("random_%d" % n_rp, rng.choice(nf, n_rp, replace=False)),
                     ("random_2000", rng.choice(nf, 2000, replace=False))]:
        d, sd, base = drop(ref, Xf, shape, yv, torch.tensor(inv[gi], dtype=torch.long), rng)
        out["sets"][name] = {"n": int(len(gi)), "drop": round(d, 4),
                             "sd": round(sd, 4), "base_auc": round(base, 4)}
        print(f"{name:28s} {len(gi):6d} {d:10.4f}", flush=True)

    print()
    for tname, tmask in [("abundant_excluded_2000", disc), ("ribosomal_%d" % n_rp, is_rp)]:
        d0, sd0, _ = drop(ref, Xf, shape, yv,
                          torch.tensor(inv[np.where(tmask)[0]], dtype=torch.long), rng)
        ms = []
        for s in range(N_SEEDS):
            gi = matched(tmask, me, det, np.random.default_rng(SEED + 200 + s))
            d, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[gi], dtype=torch.long), rng)
            ms.append(d)
            print(f"  {tname} matched seed {s+1}: {d:.4f} (n={len(gi)})", flush=True)
        mn = float(np.mean(ms))
        out["matched"][tname] = {"target_drop": round(d0, 4), "sd": round(sd0, 4),
                                 "matched_null_mean": round(mn, 4),
                                 "matched_null_values": [round(v, 4) for v in ms],
                                 "advantage": round(d0 - mn, 4),
                                 "ratio": round(d0 / mn, 2) if mn > 1e-9 else None}
        print(f"{tname}: target {d0:.4f}  matched null {mn:.4f}  "
              f"advantage {d0-mn:+.4f}\n", flush=True)

    with open(f"{OUT}/group_permutation_onek1k_{KIND}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}/group_permutation_onek1k_{KIND}.json")


if __name__ == "__main__":
    main()
