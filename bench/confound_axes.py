"""T-B6 and T-C1: confound axes for the ribosomal separation, regressions fitted inside the folds, on the
bead-sorted data (folds over cells) and on the CITE-seq data (folds grouped on donor).

Axes per cell: log library size, number of detected genes, mitochondrial fraction of counts, S and G2/M
cell-cycle scores (Tirosh lists), an activation score (a fixed list of activation and proliferation
markers, named in the record) and effectorness as diffusion pseudotime from naive (as review_controls.py:
on highly variable genes, rooted at the naive cell furthest from the memory centroid, so the root uses the
labels; computed once on all cells). Each axis alone: its AUC for memory, folded. Each axis as a control:
the 89 cytoplasmic ribosomal genes regressed on the axis with the regression fitted on the training cells
of each fold only, then an L2 logistic regression on the residuals, scored on the fold's test cells.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/confound_axes.py zheng|hao
Out: results/confound_axes_<dataset>.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, scanpy as sc
from anndata import AnnData
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "."); sys.path.insert(0, "bench"); sys.path.insert(0, os.path.expanduser("~/Dev/deepmapper")); sys.path.insert(0, "zappia")
from review_controls import S_GENES, G2M_GENES  # noqa: E402

ACT = ["CD69", "IL2RA", "CD38", "HLA-DRA", "HLA-DRB1", "TNFRSF4", "TNFRSF9", "ICOS", "CD40LG", "IFNG", "MKI67", "TFRC"]
CYTO = set(open("data/rev1201/cyto_ribo_hgnc.txt").read().split())
t0 = time.time()
log = lambda m: print(f"[{time.time()-t0:5.0f}s] {m}", flush=True)


def load(which):
    if which == "zheng":
        from pydeepmapper.io import load_10x_populations
        CD4 = os.path.expanduser("~/Dev/deepmapper/data/cd4")
        specs = [(f"{CD4}/cd4_t_helper", "Helper"), (f"{CD4}/regulatory_t", "Treg"), (f"{CD4}/naive_t", "Naive"), (f"{CD4}/memory_t", "Memory")]
        raw = load_10x_populations(specs, normalize=False, n_per_class=1000, seed=0)
        Xr = sparse.csr_matrix(np.asarray(raw.X, np.float32)); genes = np.array([str(g) for g in raw.var_names])
        y = (raw.y == raw.label_names.index("Memory")).astype(int)
        naive = (raw.y == raw.label_names.index("Naive"))
        return Xr, genes, y, naive, None, "memory against helper, regulatory and naive; 1,000 cells per population; StratifiedKFold(5) over cells"
    import hao_citeseq_test as H
    X, genes, lab = H.load()
    y = (lab["label"] == "memory").values.astype(int); groups = lab["donor"].values.astype(str)
    return X.tocsr().astype(np.float32), genes, y, (y == 0), groups, "memory against naive by surface protein; all 21,455 cells; GroupKFold(4) on donor"


def folds(y, groups):
    return list(GroupKFold(4).split(y, y, groups)) if groups is not None else list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))


def lr_auc(Xd, y, fl):
    a = []
    for tr, te in fl:
        s = StandardScaler().fit(Xd[tr]); c = LogisticRegression(max_iter=3000, C=1.0).fit(s.transform(Xd[tr]), y[tr])
        a.append(roc_auc_score(y[te], c.decision_function(s.transform(Xd[te]))))
    return float(np.mean(a))


def resid_auc(Xd, y, A, fl):
    """Regress each column of Xd on the axes A (with intercept), fitted on training cells only."""
    a = []
    for tr, te in fl:
        D_tr = np.c_[np.ones(len(tr)), A[tr]]; D_te = np.c_[np.ones(len(te)), A[te]]
        B, *_ = np.linalg.lstsq(D_tr, Xd[tr], rcond=None)
        R_tr, R_te = Xd[tr] - D_tr @ B, Xd[te] - D_te @ B
        s = StandardScaler().fit(R_tr); c = LogisticRegression(max_iter=3000, C=1.0).fit(s.transform(R_tr), y[tr])
        a.append(roc_auc_score(y[te], c.decision_function(s.transform(R_te))))
    return float(np.mean(a))


def main(which):
    Xr, genes, y, naive, groups, design = load(which)
    log(f"{which}: {Xr.shape}")
    lib = np.asarray(Xr.sum(1)).ravel(); lib[lib == 0] = 1
    ndet = np.asarray((Xr > 0).sum(1)).ravel().astype(float)
    mt = np.array([g.upper().startswith("MT-") for g in genes])
    mito = np.asarray(Xr[:, mt].sum(1)).ravel() / lib
    Xn = sparse.diags(1e4 / lib) @ Xr; Xn = Xn.tocsr(); Xn.data = np.log1p(Xn.data)
    ad = AnnData(X=Xn.copy()); ad.var_names = list(genes); ad.var_names_make_unique()
    gset = set(ad.var_names)
    sc.tl.score_genes_cell_cycle(ad, s_genes=[g for g in S_GENES if g in gset], g2m_genes=[g for g in G2M_GENES if g in gset])
    sc.tl.score_genes(ad, [g for g in ACT if g in gset], score_name="activation")
    s_sc, g2m, act = ad.obs["S_score"].to_numpy(), ad.obs["G2M_score"].to_numpy(), ad.obs["activation"].to_numpy()
    ae = ad.copy(); sc.pp.highly_variable_genes(ae, n_top_genes=2000); ae = ae[:, ae.var.highly_variable].copy()
    sc.pp.scale(ae, max_value=10); ae.X = np.nan_to_num(ae.X); sc.tl.pca(ae, n_comps=50); sc.pp.neighbors(ae, n_neighbors=15); sc.tl.diffmap(ae)
    mem_c = ae.obsm["X_pca"][y == 1].mean(0); d_to_mem = np.linalg.norm(ae.obsm["X_pca"] - mem_c, axis=1)
    naive_idx = np.where(naive)[0]; ae.uns["iroot"] = int(naive_idx[np.argmax(d_to_mem[naive_idx])]); sc.tl.dpt(ae)
    dpt = np.nan_to_num(ae.obs["dpt_pseudotime"].to_numpy(), nan=float(np.nanmedian(ae.obs["dpt_pseudotime"].to_numpy())))
    axes = {"library size (log)": np.log(lib), "detected genes": ndet, "mitochondrial fraction": mito,
            "cell cycle (S and G2/M)": np.c_[s_sc, g2m], "activation score": act, "effectorness (diffusion pseudotime)": dpt}
    fl = folds(y, groups)
    cyto_cols = np.array([i for i, g in enumerate(genes) if g in CYTO])
    Xrib = np.asarray(Xn[:, cyto_cols].todense())
    base = lr_auc(Xrib, y, fl)
    res = {"dataset": which, "design": design, "n_cells": int(len(y)), "n_ribosomal": int(len(cyto_cols)), "activation_genes": [g for g in ACT if g in gset],
           "ribosomal_only_auc": round(base, 4), "axes": {}}
    log(f"ribosomal-only {base:.4f}")
    for name, A in axes.items():
        A2 = A.reshape(len(y), -1)
        alone = lr_auc(A2, y, fl) if A2.shape[1] > 1 else max(roc_auc_score(y, A2[:, 0]), 1 - roc_auc_score(y, A2[:, 0]))
        after = resid_auc(Xrib, y, A2, fl)
        res["axes"][name] = {"alone_auc": round(float(alone), 4), "ribosomal_after_regressing_out": round(after, 4)}
        log(f"{name:36s} alone {alone:.3f}  ribosomal after {after:.4f}")
    A_all = np.c_[np.log(lib), ndet, mito, s_sc, g2m, act, dpt]
    res["all_axes_together"] = {"alone_auc": round(lr_auc(A_all, y, fl), 4), "ribosomal_after_regressing_out": round(resid_auc(Xrib, y, A_all, fl), 4)}
    log(f"all together: alone {res['all_axes_together']['alone_auc']:.3f} ribosomal after {res['all_axes_together']['ribosomal_after_regressing_out']:.4f}")
    res["seconds"] = round(time.time() - t0, 1)
    out = f"results/confound_axes_{which}.json"; json.dump(res, open(out, "w"), indent=2); log(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
