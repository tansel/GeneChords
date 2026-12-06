"""Group permutation importance: does a gene SET matter when no single gene does?

Single-gene permutation importance came out as noise on this data: the largest
drop from permuting any one gene was 0.0015 against a base AUC of 0.9938, and
two independently trained models agreed at rho 0.023. That is what a redundant
signal looks like from a single-feature test, and it is a predicted consequence
of the claim that these signals are carried by combinations.

This permutes whole sets jointly and measures the drop. If sets matter where
individual genes do not, the failure of every single-feature attribution method
is explained rather than merely observed.

The randomised model is the control: it has no signal, so no set should matter.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/group_permutation.py
Out: results/attribution_de/group_permutation.json
"""
from __future__ import annotations
import json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch, scanpy as sc
from anndata import AnnData
from sklearn.metrics import roc_auc_score
from attribution_sanity import accuracy, build_images, device_of, train, SEED

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_CELLS, N_REP = 500, 5


def auc(model, Xflat, shape, yv):
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(Xflat.view(shape)), 1)[:, 1].cpu().numpy()
    return roc_auc_score(yv, p)


def drop(model, Xflat, shape, yv, cols, rng):
    base = auc(model, Xflat, shape, yv)
    ds = []
    for _ in range(N_REP):
        saved = Xflat[:, cols].clone()
        for k, c in enumerate(cols):
            Xflat[:, c] = saved[:, k][torch.randperm(Xflat.shape[0], device=Xflat.device)]
        ds.append(base - auc(model, Xflat, shape, yv))
        Xflat[:, cols] = saved
    return float(np.mean(ds)), float(np.std(ds)), base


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
    randm = train(Xt, yt, tr, 2, nf, SEED, dev)
    with torch.no_grad():
        for n, p in randm.named_parameters():
            if p.dim() > 1: torch.nn.init.kaiming_uniform_(p, a=5**0.5)

    inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
    is_rp = np.array([bool(RIBO.match(x)) for x in genes]); n_rp = int(is_rp.sum())
    ad = AnnData(X=X.copy()); ad.var_names = genes
    sc.pp.highly_variable_genes(ad, n_top_genes=2000)
    hvg = ad.var["highly_variable"].to_numpy()
    me = X.mean(axis=0); ordr = np.argsort(-me)
    disc = np.array([i for i in ordr if not hvg[i]][:2000])
    rng = np.random.default_rng(SEED)

    sets = {"ribosomal_185": np.where(is_rp)[0], "hvg_2000": np.where(hvg)[0],
            "abundant_excluded_2000": disc}
    for s in range(3):
        sets[f"random_{n_rp}_S{s+1}"] = rng.choice(nf, n_rp, replace=False)
        sets[f"random_2000_S{s+1}"] = rng.choice(nf, 2000, replace=False)

    idx = te[:N_CELLS]; yv = yt[idx].numpy()
    out = {"n_cells": N_CELLS, "n_repeats": N_REP, "sets": {}}
    print(f"\n{'set':26s} {'n':>6s} {'AUC drop':>10s} {'sd':>7s} {'randomised model':>18s}")
    for name, gi in sets.items():
        cols = torch.tensor(inv[gi], dtype=torch.long)
        Xf = Xt[idx].reshape(len(idx), -1).clone().to(dev)
        shape = (len(idx), 1, int(np.sqrt(Xf.shape[1])), int(np.sqrt(Xf.shape[1])))
        d, sd, base = drop(ref, Xf, shape, yv, cols, rng)
        dr, _, _ = drop(randm, Xf, shape, yv, cols, rng)
        out["sets"][name] = {"n_genes": int(len(gi)), "auc_drop": round(d, 4),
                             "sd": round(sd, 4), "base_auc": round(base, 4),
                             "auc_drop_randomised_model": round(dr, 4)}
        print(f"{name:26s} {len(gi):6d} {d:10.4f} {sd:7.4f} {dr:18.4f}", flush=True)
        del Xf
    with open(f"{OUT}/group_permutation.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/group_permutation.json")


if __name__ == "__main__":
    main()
