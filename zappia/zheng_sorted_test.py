"""The test Zappia et al.'s benchmark contains no instance of.

Two things are true of every dataset in that benchmark: the labels come from
unsupervised clustering of the same expression a model would read, and the
finest annotation is lineage-level. Neither holds here. Zheng et al. (2017)
bead-sorted each CD4 population before sequencing, so the label is a physical
fact about the cell rather than a clustering output, and memory against naive is
a split within one lineage.

Arms, all scored on the same cells with the same folds and the same model:

  all           every gene in the 10x hg19 reference, 32,738
  hvg_2000      scanpy highly variable genes, chosen on the fitting fold only
  ribosomal     the ribosomal-protein genes alone
  random_N      size-matched random draws, five seeds each, for both above

Feature selection happens inside the fold. Selecting on all the data first would
let the fitting fold see the scored cells through the choice of genes, which
would flatter the HVG arm and make the comparison meaningless.

One limitation to state with any result: each sorted population is its own 10x
library, so population and library are perfectly confounded and this cannot be a
between-donor test. That confound is identical across arms, so it does not
disturb the comparison between them, but it does bound what a single arm's
absolute number means.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/zheng_sorted_test.py
Out: zappia/zheng_sorted_test.json
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/Users/tansel/Dev/deepmapper")

import numpy as np
import scanpy as sc
from anndata import AnnData
from pydeepmapper.io import load_10x_populations
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "..", "bench")); from ribo_sets import ribo_mask, ribo_report, suffix as _rsuf

HERE = Path(__file__).parent
DATA = Path("/Users/tansel/Dev/deepmapper")
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)

N_PER_CLASS = 2000
N_TOP = 2000
N_SPLITS = 5
SEED = 0

POPS = {
    "cd4_t_helper": "Helper",
    "regulatory_t": "Treg",
    "naive_t": "Naive",
    "memory_t": "Memory",
}

CONTRASTS = {
    # the within-lineage pair, both arms physically sorted
    "memory_vs_naive": (["Memory"], ["Naive"]),
    # the paper's framing
    "memory_vs_rest": (["Memory"], ["Naive", "Helper", "Treg"]),
}


def load():
    specs = [(str(DATA / "data/cd4" / d), lab) for d, lab in POPS.items()]
    ds = load_10x_populations(specs, normalize=True, n_per_class=N_PER_CLASS, seed=SEED)
    genes = np.array([str(g) for g in ds.var_names])
    labels = np.array([ds.label_names[i] for i in ds.y])
    return np.asarray(ds.X, np.float32), genes, labels


def hvg_mask(X_fit, genes, n_top):
    """HVG chosen on the fitting fold only, so the scored cells never inform it."""
    a = AnnData(X=X_fit.copy())
    a.var_names = genes
    sc.pp.highly_variable_genes(a, n_top_genes=n_top)
    return a.var["highly_variable"].to_numpy()


def score(X, y, mask_fn, n_feat_note):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    aucs, f1s, nfeat = [], [], []
    for fit_idx, sc_idx in skf.split(X, y):
        m = mask_fn(X[fit_idx], fit_idx)
        nfeat.append(int(m.sum()))
        Xf, Xs = X[fit_idx][:, m], X[sc_idx][:, m]
        s = StandardScaler().fit(Xf)
        Xf, Xs = s.transform(Xf), s.transform(Xs)
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000, n_jobs=-1)
        clf.fit(Xf, y[fit_idx])
        p = clf.predict_proba(Xs)[:, 1]
        aucs.append(roc_auc_score(y[sc_idx], p))
        f1s.append(f1_score(y[sc_idx], clf.predict(Xs), average="macro"))
    return {
        "n_features": int(np.mean(nfeat)) if n_feat_note is None else n_feat_note,
        "auc": round(float(np.mean(aucs)), 4),
        "auc_sd": round(float(np.std(aucs)), 4),
        "f1_macro": round(float(np.mean(f1s)), 4),
        "per_fold_auc": [round(a, 4) for a in aucs],
    }


def main():
    X, genes, labels = load()
    is_rp = ribo_mask(genes)
    n_rp = int(is_rp.sum())
    print(f"cells {X.shape[0]}, genes {X.shape[1]}, ribosomal-protein genes {n_rp}")
    print("populations:", {l: int((labels == l).sum()) for l in POPS.values()})

    rng = np.random.default_rng(SEED)
    out = {
        "data": "Zheng et al. 2017 bead-sorted CD4 populations, 10x hg19",
        "n_genes": int(X.shape[1]),
        "n_ribosomal": n_rp,
        "splits": f"StratifiedKFold({N_SPLITS}) on cells",
        "note": "population and 10x library are confounded; not a between-donor test",
        "contrasts": {},
    }

    for cname, (pos, neg) in CONTRASTS.items():
        keep = np.isin(labels, pos + neg)
        Xc, y = X[keep], np.isin(labels[keep], pos).astype(int)
        print(f"\n===== {cname}: {int(y.sum())} positive, {int((1-y).sum())} negative =====")
        print(f"{'arm':22s} {'nfeat':>6s} {'AUC':>8s} {'sd':>7s} {'F1':>8s}")

        arms = {}
        arms["all"] = score(Xc, y, lambda Xf, i: np.ones(len(genes), bool), len(genes))
        arms["hvg_2000"] = score(Xc, y, lambda Xf, i: hvg_mask(Xf, genes, N_TOP), N_TOP)
        arms["ribosomal"] = score(Xc, y, lambda Xf, i: is_rp, n_rp)
        for s in range(5):
            for n, tag in [(n_rp, f"random_{n_rp}"), (N_TOP, "random_2000")]:
                idx = rng.choice(len(genes), n, replace=False)
                m = np.zeros(len(genes), bool)
                m[idx] = True
                arms[f"{tag}_S{s+1}"] = score(Xc, y, lambda Xf, i, m=m: m, n)

        for a, r in arms.items():
            print(f"{a:22s} {r['n_features']:6d} {r['auc']:8.4f} "
                  f"{r['auc_sd']:7.4f} {r['f1_macro']:8.4f}")
        out["contrasts"][cname] = arms

    with open(HERE / f"zheng_sorted_test{_rsuf()}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / f'zheng_sorted_test{_rsuf()}.json'}")


if __name__ == "__main__":
    main()
