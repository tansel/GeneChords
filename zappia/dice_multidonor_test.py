"""Does the ribosomal separation replicate across donors, on FACS-sorted bulk?

The Zheng test used sorted labels but one library per population, so population
and library were confounded and there was no donor axis at all. DICE (Schmiedel
et al. 2018) sorts the same CD4 subsets from about 90 donors each, which supplies
the donor axis. It is bulk RNA-seq rather than single cell, so this replicates
the claim in a different modality rather than repeating the measurement.

Two contrasts, because the first turns out to have no dynamic range:

  memory_vs_naive     CD4_NAIVE + TREG_NAIVE against the six memory subsets.
                      The direct analogue of the single-cell claim.
  within_memory       TFH against TH1, TH2 and TH17. A distinction inside the
                      memory compartment, where a large gene set is not
                      automatically sufficient.

Ribosomal genes are restricted to protein-coding. DICE carries 10,242 processed
pseudogenes, so a bare symbol regex sweeps up about 1,030 ribosomal pseudogenes
and reports 1,216 genes where the T cell paper's definition gives 186.

Two depth controls, because TPM removes the library-size axis that mattered in
the single-cell version and replaces it with a compositional one:

  rp_total_only    total ribosomal-protein signal as a single feature. Asks how
                   much separation comes from "how much ribosome" alone.
  ribosomal_resid  every ribosomal gene residualised on that total, so the
                   overall level is gone and only the pattern within the ribosome
                   remains. Separation surviving here means the signal is which
                   ribosomal proteins, not how many, which is the reading Slavov
                   et al. (2015) and Shi et al. (2017) support.

Splitting: DICE publishes each subset's donors as contiguous column indices, so a
donor cannot be matched across subsets. Splits are over samples, and one person
may appear on both sides through two different subsets. That inflates every arm
equally and the size-matched random draws calibrate it, but it is a real limit
and must be reported with any number from this script.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/dice_multidonor_test.py
Out: zappia/dice_multidonor_test.json
"""

import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DICE = HERE.parent / "data" / "dice"
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)

N_TOP = 2000
N_SPLITS = 5
SEED = 0

CONTRASTS = {
    "memory_vs_naive": [
        ("CD4_NAIVE", 0), ("TREG_NAIVE", 0),
        ("TFH", 1), ("TH1", 1), ("TH2", 1), ("TH17", 1),
        ("THSTAR", 1), ("TREG_MEM", 1),
    ],
    "within_memory_tfh_vs_th": [
        ("TFH", 0), ("TH1", 1), ("TH2", 1), ("TH17", 1),
    ],
}

_CACHE = {}


def read_subset(name):
    if name in _CACHE:
        return _CACHE[name]
    with open(DICE / f"{name}.csv") as fh:
        r = csv.reader(fh)
        next(r)
        syms, bts, rows = [], [], []
        for row in r:
            a = (row[2].split(";") + [""])[:2]
            syms.append(a[0] if a[0] else row[0])
            bts.append(a[1])
            rows.append([float(x) for x in row[3:]])
    _CACHE[name] = (syms, bts, np.asarray(rows, np.float32).T)
    return _CACHE[name]


def load(subsets):
    ref = refbt = None
    Xs, ys = [], []
    for n, grp in subsets:
        syms, bts, X = read_subset(n)
        if ref is None:
            ref, refbt = syms, bts
        elif syms != ref:
            raise ValueError(f"{n} feature order differs")
        Xs.append(X)
        ys.append(np.full(X.shape[0], grp))
        print(f"  {n:12s} {X.shape[0]:3d} samples -> group {grp}")
    return (np.log2(np.vstack(Xs) + 1.0), np.concatenate(ys),
            np.array(ref), np.array(refbt))


def run(X, y, mask_fn, n_note, resid_on=None):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    aucs = []
    for fit_i, sc_i in skf.split(X, y):
        m = mask_fn(X[fit_i])
        Xf, Xs = X[fit_i][:, m], X[sc_i][:, m]
        if resid_on is not None:
            cf, cs = resid_on[fit_i].reshape(-1, 1), resid_on[sc_i].reshape(-1, 1)
            lr = LinearRegression().fit(cf, Xf)
            Xf, Xs = Xf - lr.predict(cf), Xs - lr.predict(cs)
        s = StandardScaler().fit(Xf)
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=5000)
        clf.fit(s.transform(Xf), y[fit_i])
        p = clf.predict_proba(s.transform(Xs))[:, 1]
        aucs.append(roc_auc_score(y[sc_i], p))
    return {"n_features": int(n_note), "auc": round(float(np.mean(aucs)), 4),
            "auc_sd": round(float(np.std(aucs)), 4),
            "per_fold": [round(a, 4) for a in aucs]}


def main():
    out = {
        "data": "DICE (Schmiedel et al. 2018) FACS-sorted CD4 subsets, bulk TPM",
        "splits": f"StratifiedKFold({N_SPLITS}) on samples",
        "limitation": "DICE donor ids are per-subset column indices, so a donor "
                      "cannot be matched across subsets and may appear on both "
                      "sides of a split through two different subsets",
        "contrasts": {},
    }

    for cname, subsets in CONTRASTS.items():
        print(f"\n{'='*66}\n{cname}\n{'='*66}")
        X, y, genes, bts = load(subsets)
        is_rp = np.array([bool(RIBO.match(g)) and b == "protein_coding"
                          for g, b in zip(genes, bts)])
        n_rp = int(is_rp.sum())
        print(f"{X.shape[0]} samples, {X.shape[1]} features, "
              f"{n_rp} ribosomal-protein genes (protein_coding only)")

        rp_total = X[:, is_rp].sum(axis=1)
        rng = np.random.default_rng(SEED)
        arms = {}
        arms["all"] = run(X, y, lambda Xf: np.ones(len(genes), bool), X.shape[1])
        arms["hvg_2000"] = run(
            X, y,
            lambda Xf: np.isin(np.arange(len(genes)),
                               np.argsort(-Xf.var(axis=0))[:N_TOP]), N_TOP)
        arms["ribosomal"] = run(X, y, lambda Xf: is_rp, n_rp)
        arms["rp_total_only"] = run(rp_total.reshape(-1, 1), y,
                                    lambda Xf: np.ones(1, bool), 1)
        arms["ribosomal_resid_on_rp_total"] = run(X, y, lambda Xf: is_rp, n_rp,
                                                  resid_on=rp_total)
        for s in range(5):
            for n, tag in [(n_rp, f"random_{n_rp}"), (N_TOP, "random_2000")]:
                idx = rng.choice(len(genes), n, replace=False)
                m = np.zeros(len(genes), bool)
                m[idx] = True
                arms[f"{tag}_S{s+1}"] = run(X, y, lambda Xf, m=m: m, n)

        print(f"\n{'arm':32s} {'nfeat':>6s} {'AUC':>8s} {'sd':>7s}")
        for a, r in arms.items():
            print(f"{a:32s} {r['n_features']:6d} {r['auc']:8.4f} {r['auc_sd']:7.4f}")

        out["contrasts"][cname] = {
            "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
            "n_ribosomal": n_rp, "arms": arms,
        }

    with open(HERE / "dice_multidonor_test.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / 'dice_multidonor_test.json'}")


if __name__ == "__main__":
    main()
