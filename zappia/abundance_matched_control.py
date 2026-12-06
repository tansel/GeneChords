"""Does the ribosomal separation survive an abundance-matched null?

The attribution sanity check (bench/attribution_sanity.py) showed that integrated
gradients over the imagified input is largely an abundance detector: an untrained
network's attribution correlates with mean expression at rho 0.82 and shares 88
of its top 100 genes with a plain abundance ranking. Ribosomal-protein genes are
among the most abundant transcripts in a cell, so any claim resting on them needs
a null matched on abundance, not a uniform random draw.

The uniform random control already run reaches AUC 0.731 on the CITE-seq data
against 0.910 for the ribosomal set. But a uniform draw is mostly low-abundance
genes, so it conflates "these genes" with "genes this well measured". This
script builds nulls matched to the ribosomal set's abundance profile by
stratified sampling within expression deciles, and re-runs the same comparison.

If the ribosomal set still leads an abundance-matched null, the claim is about
those genes. If it does not, the claim is about abundance and has to be
withdrawn.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/abundance_matched_control.py
Out: zappia/abundance_matched_control.json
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "..", "bench")); from ribo_sets import ribo_mask, ribo_report, suffix as _rsuf

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "hao2021"
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_SPLITS = 4
N_SEEDS = 10
N_BINS = 20
SEED = 0


def load():
    lab = pd.read_csv(HERE / "hao_labels.csv")
    genes = np.array([l.split("\t")[1] for l in
                      gzip.open(DATA / "GSM5008737_RNA_3P-features.tsv.gz", "rt")
                      .read().splitlines()])
    r, c, v = [], [], []
    with open(DATA / "rna_subset.coo") as fh:
        for line in fh:
            a, b, x = line.split()
            r.append(int(a) - 1); c.append(int(b) - 1); v.append(float(x))
    X = coo_matrix((v, (c, r)), shape=(len(lab), len(genes))).tocsr()
    ad = AnnData(X=X)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    return ad.X.tocsr(), genes, lab


def score(X, y, groups, mask):
    gkf = GroupKFold(n_splits=N_SPLITS)
    aucs = []
    for fit_i, sc_i in gkf.split(X, y, groups):
        Xf, Xs = X[fit_i][:, mask], X[sc_i][:, mask]
        s = StandardScaler(with_mean=False).fit(Xf)
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=3000, n_jobs=-1)
        clf.fit(s.transform(Xf), y[fit_i])
        aucs.append(roc_auc_score(y[sc_i], clf.predict_proba(s.transform(Xs))[:, 1]))
    return float(np.mean(aucs))


def main():
    X, genes, lab = load()
    y = (lab["label"] == "memory").values.astype(int)
    groups = lab["donor"].values
    is_rp = ribo_mask(genes)
    n_rp = int(is_rp.sum())

    mean_expr = np.asarray(X.mean(axis=0)).ravel()
    detected = mean_expr > 0
    print(f"{X.shape[0]:,} cells, {X.shape[1]:,} genes, {n_rp} ribosomal, "
          f"{int(detected.sum()):,} detected")

    # abundance strata over detected genes only; a null drawn from undetected
    # genes would be a null about detection rather than about identity
    q = np.quantile(mean_expr[detected], np.linspace(0, 1, N_BINS + 1))
    q[-1] += 1e-9
    bins = np.digitize(mean_expr, q[1:-1])
    rp_per_bin = np.bincount(bins[is_rp], minlength=N_BINS)
    print("\nribosomal genes per abundance bin (bin 0 = lowest):")
    print("  " + "  ".join(f"{b}:{c}" for b, c in enumerate(rp_per_bin) if c))

    rp_auc = score(X, y, groups, is_rp)
    print(f"\nribosomal set                        AUC {rp_auc:.4f}")

    rng = np.random.default_rng(SEED)
    uniform, matched = [], []
    pool = np.where(detected & ~is_rp)[0]
    for s in range(N_SEEDS):
        m = np.zeros(len(genes), bool)
        m[rng.choice(pool, n_rp, replace=False)] = True
        uniform.append(score(X, y, groups, m))

        m = np.zeros(len(genes), bool)
        for b, k in enumerate(rp_per_bin):
            if not k:
                continue
            cand = np.where(detected & ~is_rp & (bins == b))[0]
            take = min(k, len(cand))
            m[rng.choice(cand, take, replace=False)] = True
        matched.append(score(X, y, groups, m))
        print(f"  seed {s+1:2d}: uniform {uniform[-1]:.4f}   "
              f"abundance-matched {matched[-1]:.4f}")

    print(f"\nuniform random null          mean {np.mean(uniform):.4f} "
          f"(range {min(uniform):.4f} to {max(uniform):.4f})")
    print(f"abundance-matched null       mean {np.mean(matched):.4f} "
          f"(range {min(matched):.4f} to {max(matched):.4f})")
    print(f"ribosomal advantage over the matched null: "
          f"{rp_auc - np.mean(matched):+.4f}")

    out = {
        "data": "Hao et al. 2021 CITE-seq, protein-gated memory vs naive CD4",
        "n_cells": int(X.shape[0]), "n_ribosomal": n_rp,
        "n_bins": N_BINS, "n_seeds": N_SEEDS,
        "ribosomal_auc": round(rp_auc, 4),
        "uniform_null": {"mean": round(float(np.mean(uniform)), 4),
                         "values": [round(v, 4) for v in uniform]},
        "abundance_matched_null": {"mean": round(float(np.mean(matched)), 4),
                                   "values": [round(v, 4) for v in matched]},
        "advantage_over_matched": round(rp_auc - float(np.mean(matched)), 4),
    }
    with open(HERE / f"abundance_matched_control{_rsuf()}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / f'abundance_matched_control{_rsuf()}.json'}")


if __name__ == "__main__":
    main()
