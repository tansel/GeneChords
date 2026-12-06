"""Does supervised separation on genes survive Zappia et al.'s feature selection?

Zappia et al. (2025) score feature selection by integrating the data, then
classifying cells from their position in the integrated embedding. No arm of
that benchmark ever fits a model on genes. This script asks the gene-space
question directly, on the exact object their pipeline ran on
(HLCAImmune-reference.h5ad, figshare article 25999105).

Arms, all scored on the same cells with the same splits and the same model:

  all           every gene in their prepared universe
  seurat_vst    their seurat-vst-N2000 selection (keeps 2 of 183 RP genes)
  scanpy_seurat their scanpy-seurat-N2000-BatchTrue selection
  ribosomal     the 183 ribosomal-protein genes alone
  random_183    five size-matched random draws, the control for the RP arm
  random_2000   their own five random-N2000 draws

Splits are by batch: the model is fitted on cells from some batches and scored
on cells from batches never used for fitting, so no donor appears on both sides.

Normalisation is computed on the full gene set before any arm subsets it.
Normalising within an arm would let the ribosomal arm normalise itself against
its own total, which would remove the very shift being tested.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/hlca_immune_test.py
Out: zappia/hlca_immune_test.json
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
PSEUDO = re.compile(r"P\d+$")

MAX_CELLS_PER_LABEL = 3000  # keeps the fit tractable; stated in the output
SEED = 0
N_SPLITS = 4


def build_arms(var_names):
    feats = pd.read_csv(HERE / "features-HLCAImmune.tsv", sep="\t").set_index("Feature")
    feats = feats.reindex(var_names).fillna(False).astype(bool)

    rp = np.array([bool(RIBO.match(g)) and not PSEUDO.search(g) for g in var_names])

    arms = {
        "all": np.ones(len(var_names), dtype=bool),
        "seurat_vst": feats["seurat_vst_N2000"].values,
        "scanpy_seurat": feats["scanpy_seurat_N2000_BatchTrue"].values,
        "ribosomal": rp,
    }
    for s in range(1, 6):
        arms[f"random_2000_S{s}"] = feats[f"random_N2000_S{s}"].values

    rng = np.random.default_rng(SEED)
    n_rp = int(rp.sum())
    for s in range(1, 6):
        idx = rng.choice(len(var_names), size=n_rp, replace=False)
        m = np.zeros(len(var_names), dtype=bool)
        m[idx] = True
        arms[f"random_{n_rp}_S{s}"] = m
    return arms, n_rp


def score_arm(X, y, groups, labels):
    """Macro F1 and macro one-vs-rest AUC, fitted and scored across batch folds."""
    gkf = GroupKFold(n_splits=N_SPLITS)
    f1s, aucs = [], []
    for fit_idx, score_idx in gkf.split(X, y, groups):
        Xf, Xs = X[fit_idx], X[score_idx]
        sc_ = StandardScaler(with_mean=False).fit(Xf)
        Xf, Xs = sc_.transform(Xf), sc_.transform(Xs)
        clf = LogisticRegression(
            penalty="l2", C=1.0, max_iter=300, n_jobs=-1, solver="lbfgs"
        )
        clf.fit(Xf, y[fit_idx])
        pred = clf.predict(Xs)
        f1s.append(f1_score(y[score_idx], pred, average="macro"))
        prob = clf.predict_proba(Xs)
        present = np.isin(clf.classes_, np.unique(y[score_idx]))
        if present.sum() > 1:
            p = prob[:, present] / prob[:, present].sum(axis=1, keepdims=True)
            aucs.append(
                roc_auc_score(
                    y[score_idx],
                    p,
                    multi_class="ovr",
                    average="macro",
                    labels=clf.classes_[present],
                )
            )
    return float(np.mean(f1s)), float(np.mean(aucs)), [round(f, 4) for f in f1s]


def main():
    print("Reading HLCAImmune reference...")
    adata = sc.read_h5ad(HERE / "HLCAImmune-reference.h5ad")
    print(adata)
    print("\nLabels:")
    print(adata.obs["Label"].value_counts().to_string())
    print(f"\nBatches: {adata.obs['Batch'].nunique()}")

    rng = np.random.default_rng(SEED)
    keep = []
    for lab, idx in adata.obs.groupby("Label", observed=True).indices.items():
        if len(idx) > MAX_CELLS_PER_LABEL:
            idx = rng.choice(idx, MAX_CELLS_PER_LABEL, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    adata = adata[keep].copy()
    print(f"\nSubsampled to {adata.n_obs} cells "
          f"(cap {MAX_CELLS_PER_LABEL} per label, seed {SEED})")

    print("Normalising on the full gene set, then log1p...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    var_names = list(adata.var_names)
    arms, n_rp = build_arms(var_names)
    print(f"Ribosomal-protein genes in the universe: {n_rp}")

    y = adata.obs["Label"].astype(str).values
    groups = adata.obs["Batch"].astype(str).values
    labels = sorted(set(y))
    X_full = adata.X.tocsr()

    results = {}
    print(f"\n{'arm':22s} {'nfeat':>6s} {'F1-macro':>9s} {'AUC-ovr':>9s}")
    for arm, mask in arms.items():
        Xa = X_full[:, mask]
        f1, auc, folds = score_arm(Xa, y, groups, labels)
        results[arm] = {
            "n_features": int(mask.sum()),
            "f1_macro": round(f1, 4),
            "auc_ovr_macro": round(auc, 4),
            "per_fold_f1": folds,
        }
        print(f"{arm:22s} {int(mask.sum()):6d} {f1:9.4f} {auc:9.4f}")

    out = {
        "dataset": "HLCAImmune-reference (Zappia et al. 2025 prepared object)",
        "n_cells_scored": int(adata.n_obs),
        "n_labels": len(labels),
        "labels": labels,
        "n_batches": int(pd.Series(groups).nunique()),
        "cap_per_label": MAX_CELLS_PER_LABEL,
        "splits": f"GroupKFold({N_SPLITS}) on Batch",
        "model": "L2 logistic regression, C=1, on log1p CP10K, scaled without centring",
        "n_ribosomal": n_rp,
        "arms": results,
    }
    with open(HERE / "hlca_immune_test.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / 'hlca_immune_test.json'}")


if __name__ == "__main__":
    main()
