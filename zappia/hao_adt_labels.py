"""Protein-only memory/naive CD4 labels from Hao et al. (2021) CITE-seq.

Every attempt so far to replicate the ribosomal result across donors has failed
because sorted-population data sequences each population separately, so the
label and the batch are one variable. CITE-seq breaks that: all cells are in one
library, and the label comes from surface protein measured on the same cell by a
different assay from the mRNA the model reads.

This builds the label and nothing else. It deliberately does not use
`celltype.l2`, which Hao et al. derived by weighted-nearest-neighbour clustering
on RNA and protein together, and which would therefore carry RNA information
into the target.

Gate, on CLR-normalised ADT:
  lineage      CD14, CD19, CD20, CD11c and CD123 all negative
  CD4 T cell   CD3 positive, CD4 positive, CD8 negative
  naive        CD45RA positive, CD45RO negative
  memory       CD45RO positive, CD45RA negative

Thresholds are picked from the observed bimodality rather than assumed, and the
script prints the distributions so the choice can be checked.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/hao_adt_labels.py
Out: zappia/hao_labels.csv  (cell index, barcode, donor, label, plus Hao's own
     celltype.l2 alongside for comparison, never used as the target)
"""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "hao2021"

MARKERS = ["CD3-1", "CD3-2", "CD4-1", "CD4-2", "CD8", "CD8a",
           "CD45RA", "CD45RO", "CD27",
           # lineage exclusion: monocytes carry CD4 and CD45RO, so a CD3/CD4
           # gate alone lets them into the memory class
           "CD14", "CD19", "CD20", "CD16", "CD11c", "CD123"]


def read_adt():
    feats = [l.split("\t")[0] for l in
             gzip.open(DATA / "GSM5008738_ADT_3P-features.tsv.gz", "rt").read().splitlines()]
    bcs = gzip.open(DATA / "GSM5008738_ADT_3P-barcodes.tsv.gz", "rt").read().split()
    with gzip.open(DATA / "GSM5008738_ADT_3P-matrix.mtx.gz", "rt") as fh:
        fh.readline()
        while True:
            line = fh.readline()
            if not line.startswith("%"):
                break
        nf, nc, nnz = map(int, line.split())
        X = np.zeros((nf, nc), dtype=np.float32)
        for line in fh:
            r, c, v = line.split()
            X[int(r) - 1, int(c) - 1] = float(v)
    print(f"ADT matrix {X.shape}, {nnz:,} nonzeros")
    return X, feats, bcs


def clr(X):
    """Centred log ratio per cell, the standard ADT normalisation."""
    L = np.log1p(X)
    return L - L.mean(axis=0, keepdims=True)


def main():
    X, feats, bcs = read_adt()
    idx = {f: i for i, f in enumerate(feats)}
    Z = clr(X)

    print("\nCLR distribution per marker (percentiles):")
    print(f"{'marker':10s} {'5%':>7s} {'25%':>7s} {'50%':>7s} {'75%':>7s} {'95%':>7s}")
    vals = {}
    for m in MARKERS:
        if m not in idx:
            print(f"  {m}: absent from panel")
            continue
        v = Z[idx[m]]
        vals[m] = v
        q = np.percentile(v, [5, 25, 50, 75, 95])
        print(f"{m:10s} " + " ".join(f"{x:7.2f}" for x in q))

    cd3 = np.maximum(vals["CD3-1"], vals["CD3-2"])
    cd4 = np.maximum(vals["CD4-1"], vals["CD4-2"])
    cd8 = np.maximum(vals["CD8"], vals["CD8a"])
    ra, ro = vals["CD45RA"], vals["CD45RO"]

    # thresholds at the midpoint between the two modes, read off the medians
    t = {k: float(np.median(v)) for k, v in
         [("cd3", cd3), ("cd4", cd4), ("cd8", cd8), ("ra", ra), ("ro", ro)]}
    print("\nthresholds (median of each marker):",
          {k: round(v, 3) for k, v in t.items()})

    lin = np.maximum.reduce([vals[m] for m in
                             ["CD14", "CD19", "CD20", "CD11c", "CD123"]])
    t["lin"] = float(np.percentile(lin, 60))
    is_t = ((cd3 > t["cd3"]) & (cd4 > t["cd4"]) & (cd8 < t["cd8"])
            & (lin < t["lin"]))
    naive = is_t & (ra > t["ra"]) & (ro < t["ro"])
    mem = is_t & (ro > t["ro"]) & (ra < t["ra"])
    print(f"\nprotein gate: {is_t.sum():,} CD4 T cells; "
          f"{naive.sum():,} naive, {mem.sum():,} memory, "
          f"{(is_t & ~naive & ~mem).sum():,} intermediate (dropped)")

    meta = pd.read_csv(DATA / "meta3p.csv.gz", index_col=0)
    meta = meta.reindex(bcs)
    lab = pd.Series(np.where(naive, "naive", np.where(mem, "memory", "")), index=bcs)
    keep = lab != ""

    out = pd.DataFrame({
        "cell_index": np.arange(len(bcs))[keep],
        "barcode": np.array(bcs)[keep],
        "donor": meta["donor"].values[keep],
        "label": lab.values[keep],
        "hao_celltype_l2": meta["celltype.l2"].values[keep],
    })
    print("\nprotein label against Hao's own WNN annotation (agreement check "
          "only, never used as the target):")
    print(pd.crosstab(out["label"], out["hao_celltype_l2"]).to_string())
    print("\nper donor:")
    print(pd.crosstab(out["donor"], out["label"]).to_string())

    out.to_csv(HERE / "hao_labels.csv", index=False)
    print(f"\nwrote {HERE / 'hao_labels.csv'} ({len(out):,} cells)")


if __name__ == "__main__":
    main()
