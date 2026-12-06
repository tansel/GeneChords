"""Standard scanpy pipeline as a benchmark baseline (the DR-based comparator).

Runs the canonical workflow, HVG → scale → PCA → neighbors → Leiden, and reports the
three comparison axes from docs/paper-cases.md:
  * clustering vs ground-truth labels (ARI, NMI, homogeneity, completeness),
  * a fair SUPERVISED baseline (logistic regression on the PCA embedding, held-out),
  * marker genes (`rank_genes_groups`, Wilcoxon) per class.

This is deliberately the *textbook* scanpy path (with dimension reduction) so the
head-to-head with DeepMapper (no DR, no filtering) is apples-to-apples on inputs and
labels. Seurat parity is a sibling R script (bench/seurat_pipeline.R, TODO).
"""
from __future__ import annotations

from typing import Dict, List


def run_scanpy(ds, n_top_genes: int = 2000, n_pcs: int = 50, resolution: float = 1.0,
               test_size: float = 0.25, seed: int = 0, n_markers: int = 25) -> Dict:
    """Run the standard scanpy pipeline on a pydeepmapper.io.Dataset. Returns a report."""
    import time
    import numpy as np
    import anndata as ad
    import scanpy as sc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                                 homogeneity_score, completeness_score, accuracy_score)
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    a = ad.AnnData(np.asarray(ds.X, dtype=np.float32))
    a.var_names = ds.var_names
    a.obs["label"] = [ds.label_names[i] for i in ds.y]

    # standard DR workflow
    sc.pp.highly_variable_genes(a, n_top_genes=min(n_top_genes, a.n_vars))
    a_hvg = a[:, a.var["highly_variable"]].copy()
    sc.pp.scale(a_hvg, max_value=10)
    # zero-variance / already-processed inputs can leave NaN/inf after scaling -> guard
    a_hvg.X = np.nan_to_num(np.asarray(a_hvg.X), nan=0.0, posinf=10.0, neginf=-10.0)
    sc.tl.pca(a_hvg, n_comps=min(n_pcs, a_hvg.n_vars - 1, a_hvg.n_obs - 1))
    sc.pp.neighbors(a_hvg, use_rep="X_pca")
    sc.tl.leiden(a_hvg, resolution=resolution, flavor="igraph", n_iterations=2,
                 directed=False, random_state=seed)
    clusters = a_hvg.obs["leiden"].astype("category").cat.codes.to_numpy()

    # clustering vs labels
    y = ds.y
    clustering = {
        "ari": float(adjusted_rand_score(y, clusters)),
        "nmi": float(normalized_mutual_info_score(y, clusters)),
        "homogeneity": float(homogeneity_score(y, clusters)),
        "completeness": float(completeness_score(y, clusters)),
        "n_clusters": int(len(set(clusters))),
    }

    # supervised baseline on the PCA embedding (held-out)
    Xp = a_hvg.obsm["X_pca"]
    Xtr, Xte, ytr, yte = train_test_split(Xp, y, test_size=test_size,
                                          random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    supervised = {"pca_logreg_accuracy": float(accuracy_score(yte, clf.predict(Xte)))}

    # markers per class (on HVG, standard)
    a_hvg.obs["label"] = a.obs["label"].values
    sc.tl.rank_genes_groups(a_hvg, "label", method="wilcoxon")
    markers: Dict[str, List[str]] = {}
    names = a_hvg.uns["rank_genes_groups"]["names"]
    for grp in names.dtype.names:
        markers[grp] = [str(g) for g in names[grp][:n_markers]]

    n_hvg_kept = int(a.var["highly_variable"].sum())
    return {
        "tool": "scanpy",
        "n_cells": int(ds.n_cells), "n_genes": int(ds.n_genes),
        "n_hvg_kept": n_hvg_kept, "n_pcs": int(Xp.shape[1]),
        "clustering": clustering, "supervised": supervised,
        "markers": markers, "seconds": round(time.time() - t0, 2),
        "hvg_gene_names": [ds.var_names[i] for i in
                           np.where(a.var["highly_variable"].to_numpy())[0]],
    }


def marker_overlap(deepmapper_top: List[str], scanpy_markers: Dict[str, List[str]],
                   hvg_genes: List[str]) -> Dict:
    """Compare DeepMapper's accumulated top genes against scanpy DE markers, and report
    how many DeepMapper genes were *dropped by HVG selection* (the weak-signal claim)."""
    sc_all = set(g for gs in scanpy_markers.values() for g in gs)
    hvg = set(hvg_genes)
    dm = list(deepmapper_top)
    inter = [g for g in dm if g in sc_all]
    dropped = [g for g in dm if g not in hvg]      # DeepMapper genes HVG would discard
    return {
        "deepmapper_top_n": len(dm),
        "in_scanpy_markers": len(inter),
        "jaccard_vs_scanpy": (len(inter) / len(set(dm) | sc_all)) if (dm or sc_all) else 0.0,
        "dropped_by_hvg": dropped,
        "dropped_by_hvg_frac": (len(dropped) / len(dm)) if dm else 0.0,
    }
