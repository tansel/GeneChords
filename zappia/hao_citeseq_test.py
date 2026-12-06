"""Does the ribosomal separation hold across donors, on protein-defined labels?

This is the test the sorted data could not provide. In Zheng et al. (2017) each
sorted population is its own library, so population and batch are one variable
and there is no donor axis. In DICE and Monaco the same confound appears at the
subset level, badly enough that thirty random genes separate DICE's helper
subsets at AUC 1.000. CITE-seq removes both problems at once: every cell sits in
the same library, and the label is a surface protein measured on that same cell
by a different assay from the mRNA the model reads.

Labels come from `hao_adt_labels.py`, gated on CLR-normalised ADT alone. Hao's
own `celltype.l2` is never used as a target, because they derived it by
clustering RNA and protein together, which would put RNA into the label.

Splits are by donor: fitted on six donors, scored on the two that were not used
for fitting, four folds covering all eight. Highly variable genes are chosen
inside each fitting fold, so the scored donors never inform the selection.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/hao_citeseq_test.py
Out: zappia/hao_citeseq_test.json
"""

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.sparse import coo_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "..", "bench")); from ribo_sets import ribo_mask, ribo_report, suffix as _rsuf

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "hao2021"
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)

N_TOP = 2000
N_SPLITS = 4
SEED = 0


def load():
    lab = pd.read_csv(HERE / "hao_labels.csv")
    genes = np.array([l.split("\t")[1] for l in
                      gzip.open(DATA / "GSM5008737_RNA_3P-features.tsv.gz", "rt")
                      .read().splitlines()])
    rows, cols, vals = [], [], []
    with open(DATA / "rna_subset.coo") as fh:
        for line in fh:
            r, c, v = line.split()
            rows.append(int(r) - 1)
            cols.append(int(c) - 1)
            vals.append(float(v))
    X = coo_matrix((vals, (cols, rows)),
                   shape=(len(lab), len(genes))).tocsr()
    print(f"matrix {X.shape}, {X.nnz:,} nonzeros")
    return X, genes, lab


def hvg_mask(Xf, genes, n_top):
    a = AnnData(X=Xf.copy())
    a.var_names = genes
    sc.pp.highly_variable_genes(a, n_top_genes=n_top)
    return a.var["highly_variable"].to_numpy()


def score(X, y, groups, mask_fn, n_note):
    gkf = GroupKFold(n_splits=N_SPLITS)
    aucs, f1s = [], []
    for fit_i, sc_i in gkf.split(X, y, groups):
        m = mask_fn(X[fit_i])
        Xf, Xs = X[fit_i][:, m], X[sc_i][:, m]
        s = StandardScaler(with_mean=False).fit(Xf)
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=3000, n_jobs=-1)
        clf.fit(s.transform(Xf), y[fit_i])
        p = clf.predict_proba(s.transform(Xs))[:, 1]
        aucs.append(roc_auc_score(y[sc_i], p))
        f1s.append(f1_score(y[sc_i], clf.predict(s.transform(Xs)), average="macro"))
    return {"n_features": int(n_note),
            "auc": round(float(np.mean(aucs)), 4),
            "auc_sd": round(float(np.std(aucs)), 4),
            "f1_macro": round(float(np.mean(f1s)), 4),
            "per_fold_auc": [round(a, 4) for a in aucs]}


def main():
    X, genes, lab = load()
    y = (lab["label"] == "memory").values.astype(int)
    groups = lab["donor"].values
    is_rp = ribo_mask(genes)
    n_rp = int(is_rp.sum())
    print(f"{X.shape[0]:,} cells, {X.shape[1]:,} genes, {n_rp} ribosomal-protein genes")
    print(f"memory {int(y.sum()):,}, naive {int((1-y).sum()):,}, "
          f"donors {len(set(groups))}")

    ad = AnnData(X=X)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    X = ad.X.tocsr()

    rng = np.random.default_rng(SEED)
    arms = {}
    arms["all"] = score(X, y, groups, lambda Xf: np.ones(len(genes), bool), len(genes))
    arms["hvg_2000"] = score(X, y, groups,
                             lambda Xf: hvg_mask(Xf, genes, N_TOP), N_TOP)
    arms["ribosomal"] = score(X, y, groups, lambda Xf: is_rp, n_rp)
    for s in range(5):
        for n, tag in [(n_rp, f"random_{n_rp}"), (N_TOP, "random_2000")]:
            idx = rng.choice(len(genes), n, replace=False)
            m = np.zeros(len(genes), bool)
            m[idx] = True
            arms[f"{tag}_S{s+1}"] = score(X, y, groups, lambda Xf, m=m: m, n)

    print(f"\n{'arm':22s} {'nfeat':>6s} {'AUC':>8s} {'sd':>7s} {'F1':>8s}")
    for a, r in arms.items():
        print(f"{a:22s} {r['n_features']:6d} {r['auc']:8.4f} "
              f"{r['auc_sd']:7.4f} {r['f1_macro']:8.4f}")

    out = {
        "data": "Hao et al. 2021 PBMC CITE-seq (GSE164378), 3' library",
        "label": "protein-only gate on CLR-normalised ADT; Hao celltype.l2 never used",
        "n_cells": int(X.shape[0]), "n_genes": int(X.shape[1]),
        "n_ribosomal": n_rp, "n_donors": int(len(set(groups))),
        "splits": f"GroupKFold({N_SPLITS}) on donor: fitted on six, scored on two",
        "arms": arms,
    }
    with open(HERE / f"hao_citeseq_test{_rsuf()}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / f'hao_citeseq_test{_rsuf()}.json'}")


if __name__ == "__main__":
    main()
