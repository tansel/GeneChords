"""Cache a balanced OneK1K CD4 subset in the same form as the Zheng and Hao caches.

Third dataset for the replication. Zheng was sorted, so its label and its batch
were the same thing. Hao gave protein-gated labels across 8 donors. OneK1K gives
981 donors on one assay (10x 3' v2), with labels from expression, so label and
donor are fully crossed and the split can be taken on donor.

Cells are drawn evenly across donors so no donor dominates either class.

Run: python bench/prep_onek1k_images.py
Out: cache/onek1k_sanity_input.npz
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, anndata as ad, scanpy as sc
from pathlib import Path

SRC = Path("data/onek1k/onek1k.h5ad")
OUT = Path("cache/onek1k_sanity_input.npz")
N_PER_CLASS = 5000
MEMORY = ["central memory CD4-positive, alpha-beta T cell",
          "effector memory CD4-positive, alpha-beta T cell"]
NAIVE = ["naive thymus-derived CD4-positive, alpha-beta T cell"]
SEED = 0


def even_over_donors(idx, donors, n, rng):
    """Take n cells from idx, spread as evenly as possible over donors."""
    by = {}
    for i in idx: by.setdefault(donors[i], []).append(i)
    for k in by: rng.shuffle(by[k])
    keys, out, r = sorted(by), [], 0
    while len(out) < n:
        took = 0
        for k in keys:
            if r < len(by[k]):
                out.append(by[k][r]); took += 1
                if len(out) == n: break
        if not took: break
        r += 1
    return np.array(sorted(out))


def main():
    a = ad.read_h5ad(SRC, backed="r")
    ct = a.obs["cell_type"].astype(str).values
    donors = a.obs["donor_id"].astype(str).values
    rng = np.random.default_rng(SEED)

    mem = np.where(np.isin(ct, MEMORY))[0]
    nai = np.where(np.isin(ct, NAIVE))[0]
    print(f"pool: {len(mem)} memory, {len(nai)} naive, {len(set(donors))} donors")

    km = even_over_donors(mem, donors, N_PER_CLASS, rng)
    kn = even_over_donors(nai, donors, N_PER_CLASS, rng)
    keep = np.sort(np.concatenate([km, kn]))
    y = np.isin(keep, km).astype(int)

    sub = a[keep].to_memory()
    X = sub.X
    mx = float(X.max())
    isint = float(np.abs(X.data - np.round(X.data)).max()) < 1e-6 if hasattr(X, "data") else False
    print(f"X max {mx:.3f}, integral {isint} -> {'raw counts' if isint else 'already transformed'}")
    t = ad.AnnData(X=X.copy())
    if isint:
        sc.pp.normalize_total(t, target_sum=1e4); sc.pp.log1p(t)
    Xs = np.asarray(t.X.todense() if hasattr(t.X, "todense") else t.X, dtype=np.float32)

    genes = np.array(sub.var["feature_name"].astype(str).values)
    dsub = donors[keep]
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, X=Xs, y=y, genes=genes, donor=dsub,
                        labels=np.array(["naive", "memory"]))
    print(f"cached {Xs.shape}, memory {int(y.sum())}, naive {int((1-y).sum())}, "
          f"donors {len(set(dsub))}")


if __name__ == "__main__":
    main()
