"""Does the ribosomal reliance result replicate across datasets? With sizes matched.

Two problems with the earlier runs, fixed here.

The abundance-matched null was not size-matched. `matched()` draws within expression
deciles from outside the target, so when the target already contains most of the
abundant genes there are not enough candidates left and it returns fewer: 363 genes
against a target of 2,000. Permuting 2,000 genes and permuting 363 are not the same
experiment. Here the target is subsampled to the null's size, repeatedly, and the
comparison is made at equal n. The full-target drop is reported alongside it, labelled.

And the result had only ever been measured on one dataset per backbone. This runs
three datasets by two backbones, so dataset and architecture can be told apart.

Zheng is sorted, so its label and its batch are the same thing and its split is on
cells. Hao and OneK1K carry donors, so their splits are on donor.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/group_permutation_crossdata.py
Out: results/attribution_de/group_permutation_crossdata.json
"""
from __future__ import annotations
import gc, json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from attribution_sanity import build_images, device_of, SEED
from attribution_methods_dense import fit, auc_of
from group_permutation import drop
from group_permutation_matched import matched

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_CELLS, N_SEEDS = 400, 5
KINDS = os.environ.get("CD_KINDS", "mlp,cnn").split(",")
DATASETS = [("zheng_sorted", "cache/cd4_sanity_input.npz", None),
            ("hao_citeseq", "cache/hao_sanity_input.npz", "donor"),
            ("onek1k", "cache/onek1k_sanity_input.npz", "donor")]
CAP = int(os.environ.get("CD_CAP", 2000))   # cells per dataset, so arms match


def split(z, y, donor, rng, mode):
    """mode='cells' puts cells from one donor on both sides; mode='donor' does not."""
    if donor is None or mode == "cells":
        o = rng.permutation(len(y)); n = int(0.25 * len(y))
        return o[n:], o[:n], "cells"
    uds = np.array(sorted(set(donor))); rng.shuffle(uds)
    te_d = set(uds[:int(round(0.25 * len(uds)))].tolist())
    ist = np.array([d in te_d for d in donor])
    return np.where(~ist)[0], np.where(ist)[0], "donor"


def main():
    dev, _ = device_of()
    out = {"note": "target subsampled to the matched null's size; full-target drop "
                   "reported separately and is NOT size-matched", "runs": {}}
    for dname, path, dkey in DATASETS:
        z = np.load(path, allow_pickle=True)
        X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
        donor = z[dkey] if dkey and dkey in z else None
        rng0 = np.random.default_rng(SEED)
        if len(y) > CAP:
            per = CAP // 2
            keep = np.concatenate([rng0.choice(np.where(y == k)[0], min(per, (y == k).sum()),
                                               replace=False) for k in np.unique(y)])
            keep.sort(); X, y = X[keep], y[keep]
            donor = donor[keep] if donor is not None else None
        nf = X.shape[1]
        for mode in (["cells", "donor"] if donor is not None else ["cells"]):
         tr_i, te_i, how = split(z, y, donor, np.random.default_rng(SEED), mode)
         tr, te = torch.tensor(tr_i), torch.tensor(te_i)
         Xt, perm = build_images(X, SEED, nf)
         yt = torch.tensor(y, dtype=torch.int64)
         inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
         is_rp = np.array([bool(RIBO.match(g)) for g in genes]); n_rp = int(is_rp.sum())
         me = X.mean(axis=0); det = me > 0
         print(f"\n{'='*74}\n{dname}: {len(y)} cells, {nf} genes, split on {how}; "
               f"{n_rp} ribosomal\n{'='*74}", flush=True)

         for kind in KINDS:
             ref = fit(kind, Xt, yt, tr, nf, dev)
             a = auc_of(ref, Xt, yt, te, dev)
             idx = te[:N_CELLS]; yv = yt[idx].numpy()
             Xf = Xt[idx].reshape(len(idx), -1).contiguous().clone().to(dev)
             side = int(np.sqrt(Xf.shape[1])); shape = (len(idx), 1, side, side)
             rng = np.random.default_rng(SEED)
             full, _, base = drop(ref, Xf, shape, yv,
                                  torch.tensor(inv[np.where(is_rp)[0]], dtype=torch.long), rng)
             nulls, tgts = [], []
             for s in range(N_SEEDS):
                 gi = matched(is_rp, me, det, np.random.default_rng(SEED + 200 + s))
                 dn, _, _ = drop(ref, Xf, shape, yv,
                                 torch.tensor(inv[gi], dtype=torch.long), rng)
                 nulls.append(dn)
                 # size-match the target to this null
                 tsub = np.random.default_rng(SEED + 300 + s).choice(
                     np.where(is_rp)[0], min(len(gi), n_rp), replace=False)
                 dt, _, _ = drop(ref, Xf, shape, yv,
                                 torch.tensor(inv[tsub], dtype=torch.long), rng)
                 tgts.append(dt)
             mn, mt = float(np.mean(nulls)), float(np.mean(tgts))
             ratio = mt / mn if mn > 1e-9 else None
             key = f"{dname}/{kind}/{how}-split"
             out["runs"][key] = {
                 "dataset": dname, "backbone": kind, "split": how,
                 "donors_available": donor is not None,
                 "n_cells": int(len(y)), "n_ribosomal": n_rp,
                 "reference_auc": round(a, 4), "base_auc_on_scored_cells": round(base, 4),
                 "ribosomal_drop_full_set_NOT_size_matched": round(full, 4),
                 "matched_null_n": int(len(gi)),
                 "ribosomal_drop_size_matched": round(mt, 5),
                 "matched_null_drop": round(mn, 5),
                 "advantage": round(mt - mn, 5),
                 "ratio": round(ratio, 2) if ratio else None}
             print(f"  {dname:13s} {kind:5s} [{how:5s}-split] AUC {a:.4f} | ribo(n={len(gi)}) "
                   f"{mt:.5f} vs null {mn:.5f} -> ratio "
                   f"{ratio if ratio is None else round(ratio,2)}", flush=True)
             del ref, Xf; gc.collect()
             if dev == "mps": torch.mps.empty_cache()
        del Xt; gc.collect()

    with open(f"{OUT}/group_permutation_crossdata.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/group_permutation_crossdata.json")
    print(f"\n{'run':34s} {'AUC':>7s} {'ribo':>9s} {'null':>9s} {'ratio':>7s}")
    for k, v in out["runs"].items():
        print(f"{k:34s} {v['reference_auc']:7.4f} {v['ribosomal_drop_size_matched']:9.5f} "
              f"{v['matched_null_drop']:9.5f} {str(v['ratio']):>7s}")


if __name__ == "__main__":
    main()
