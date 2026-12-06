"""Does variance selection discard a stratum that carries the signal?

The abundance-matched control showed that the ribosomal set's advantage over a
uniform random draw is an abundance effect, not a property of those genes. That
kills the ribosome-specific claim but suggests a more general one: variance-based
selection systematically discards abundant, low-variance genes, and that stratum
may carry recoverable discriminative signal.

This is the comparison that decides it, and it has not been run anywhere. The
key arm is `abundant_excluded_by_hvg`: the 2,000 most abundant genes that highly
variable gene selection leaves out. If a set the pipeline throws away matches or
beats the set it keeps, at the same size, the claim is demonstrated on its own
terms rather than through a gene family.

Arms, all at 2,000 features except the bounds:

  all                          every gene in the reference
  hvg_2000                     what the standard pipeline keeps
  top2000_by_abundance         a naive alternative criterion
  abundant_excluded_by_hvg     the discarded abundant stratum  <- the point
  random_2000                  floor, five seeds
  abundance_matched_to_hvg     random, matched to the HVG set's abundance
                               profile, five seeds. Tests whether HVG's own
                               advantage is itself an abundance effect.

Everything is selected inside the fitting fold, so the scored donors never inform
which genes are used. Splits are by donor: fitted on six, scored on the two not
used for fitting.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/stratum_test.py
Out: zappia/stratum_test.json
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

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "hao2021"
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_TOP = 2000
N_SPLITS = 4
N_SEEDS = 5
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


def hvg_mask(Xf, genes, n_top):
    a = AnnData(X=Xf.copy())
    a.var_names = genes
    sc.pp.highly_variable_genes(a, n_top_genes=n_top)
    return a.var["highly_variable"].to_numpy()


def matched_mask(target, mean_expr, detected, rng, n_bins=N_BINS):
    """Random genes reproducing `target`'s abundance profile, drawn from
    detected genes outside `target`."""
    q = np.quantile(mean_expr[detected], np.linspace(0, 1, n_bins + 1))
    q[-1] += 1e-9
    bins = np.digitize(mean_expr, q[1:-1])
    per_bin = np.bincount(bins[target], minlength=n_bins)
    m = np.zeros(len(mean_expr), bool)
    for b, k in enumerate(per_bin):
        if not k:
            continue
        cand = np.where(detected & ~target & (bins == b))[0]
        if len(cand):
            m[rng.choice(cand, min(k, len(cand)), replace=False)] = True
    return m


def score(X, y, groups, mask_fn):
    gkf = GroupKFold(n_splits=N_SPLITS)
    aucs, sizes = [], []
    for fit_i, sc_i in gkf.split(X, y, groups):
        m = mask_fn(X[fit_i])
        sizes.append(int(m.sum()))
        Xf, Xs = X[fit_i][:, m], X[sc_i][:, m]
        s = StandardScaler(with_mean=False).fit(Xf)
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=3000, n_jobs=-1)
        clf.fit(s.transform(Xf), y[fit_i])
        aucs.append(roc_auc_score(y[sc_i], clf.predict_proba(s.transform(Xs))[:, 1]))
    return {"auc": round(float(np.mean(aucs)), 4),
            "sd": round(float(np.std(aucs)), 4),
            "n_features": int(np.mean(sizes))}


def main():
    X, genes, lab = load()
    y = (lab["label"] == "memory").values.astype(int)
    groups = lab["donor"].values
    is_rp = np.array([bool(RIBO.match(g)) for g in genes])
    print(f"{X.shape[0]:,} cells, {X.shape[1]:,} genes, {len(set(groups))} donors")

    rng = np.random.default_rng(SEED)
    arms = {}

    arms["all"] = score(X, y, groups, lambda Xf: np.ones(len(genes), bool))
    arms["hvg_2000"] = score(X, y, groups, lambda Xf: hvg_mask(Xf, genes, N_TOP))

    def top_abundance(Xf):
        me = np.asarray(Xf.mean(axis=0)).ravel()
        m = np.zeros(len(genes), bool)
        m[np.argsort(-me)[:N_TOP]] = True
        return m
    arms["top2000_by_abundance"] = score(X, y, groups, top_abundance)

    def abundant_excluded(Xf):
        me = np.asarray(Xf.mean(axis=0)).ravel()
        hv = hvg_mask(Xf, genes, N_TOP)
        order = np.argsort(-me)
        keep = [i for i in order if not hv[i]][:N_TOP]
        m = np.zeros(len(genes), bool)
        m[keep] = True
        return m
    arms["abundant_excluded_by_hvg"] = score(X, y, groups, abundant_excluded)

    for s in range(N_SEEDS):
        idx = rng.choice(len(genes), N_TOP, replace=False)
        m = np.zeros(len(genes), bool); m[idx] = True
        arms[f"random_2000_S{s+1}"] = score(X, y, groups, lambda Xf, m=m: m)

    for s in range(N_SEEDS):
        r2 = np.random.default_rng(SEED + 50 + s)

        def matched(Xf, r2=r2):
            me = np.asarray(Xf.mean(axis=0)).ravel()
            det = me > 0
            return matched_mask(hvg_mask(Xf, genes, N_TOP), me, det, r2)
        arms[f"abundance_matched_to_hvg_S{s+1}"] = score(X, y, groups, matched)

    print(f"\n{'arm':34s} {'nfeat':>6s} {'AUC':>8s} {'sd':>7s}")
    for a, r in arms.items():
        print(f"{a:34s} {r['n_features']:6d} {r['auc']:8.4f} {r['sd']:7.4f}")

    # how much of the discarded stratum is ribosomal, for the record
    hv_full = hvg_mask(X, genes, N_TOP)
    me_full = np.asarray(X.mean(axis=0)).ravel()
    order = np.argsort(-me_full)
    disc = [i for i in order if not hv_full[i]][:N_TOP]
    frac_rp = float(is_rp[disc].mean())
    print(f"\nribosomal share of the discarded abundant stratum: {frac_rp:.3%} "
          f"({int(is_rp[disc].sum())} of {N_TOP})")

    out = {"data": "Hao et al. 2021 CITE-seq, protein-gated memory vs naive CD4",
           "splits": f"GroupKFold({N_SPLITS}) on donor, selection inside the fitting fold",
           "n_cells": int(X.shape[0]),
           "ribosomal_share_of_discarded_stratum": round(frac_rp, 4),
           "arms": arms}
    with open(HERE / "stratum_test.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / 'stratum_test.json'}")


if __name__ == "__main__":
    main()
