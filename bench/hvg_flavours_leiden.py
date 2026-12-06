"""T-B10: the variance filter under three flavours and three sizes, and a Leiden resolution sweep, on the
bead-sorted CD4+ populations.

For each scanpy flavour (seurat and cell_ranger on log-normalised data, seurat_v3 on counts) and each size
(2,000, 3,000, 5,000 genes), the number of the 89 cytoplasmic ribosomal-protein genes the selection keeps.
Then the standard workflow (seurat 2,000, scale, 50 principal components, 15 neighbours) clustered with
Leiden at six resolutions, scored by the adjusted Rand index against the four sorted labels and against
memory versus the rest, and by the best single cluster's F1 for memory.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/hvg_flavours_leiden.py
Out: results/hvg_flavours_leiden.json
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, scanpy as sc
from anndata import AnnData
from sklearn.metrics import adjusted_rand_score, f1_score
sys.path.insert(0, "."); sys.path.insert(0, "bench"); sys.path.insert(0, os.path.expanduser("~/Dev/deepmapper"))
from pydeepmapper.io import load_10x_populations

CYTO = set(open("data/rev1201/cyto_ribo_hgnc.txt").read().split())
t0 = time.time()
CD4 = os.path.expanduser("~/Dev/deepmapper/data/cd4")
specs = [(f"{CD4}/cd4_t_helper", "Helper"), (f"{CD4}/regulatory_t", "Treg"), (f"{CD4}/naive_t", "Naive"), (f"{CD4}/memory_t", "Memory")]
raw = load_10x_populations(specs, normalize=False, n_per_class=1000, seed=0)
Xr = np.asarray(raw.X, np.float32); genes = [str(g) for g in raw.var_names]
labels = np.array([raw.label_names[i] for i in raw.y]); y = (labels == "Memory").astype(int)
counts = AnnData(X=Xr.copy()); counts.var_names = genes; counts.var_names_make_unique()
sc.pp.filter_genes(counts, min_cells=1)
logn = counts.copy(); sc.pp.normalize_total(logn, target_sum=1e4); sc.pp.log1p(logn)
is_c = np.array([g in CYTO for g in logn.var_names])
res = {"n_cells": int(len(y)), "n_genes_detected_in_any_cell": int(counts.n_vars), "n_cytoplasmic": int(is_c.sum()), "hvg": {}, "leiden": {}}
for flavour, src in (("seurat", logn), ("cell_ranger", logn), ("seurat_v3", counts)):
    for n in (2000, 3000, 5000):
        a = src.copy()
        sc.pp.highly_variable_genes(a, flavor=flavour, n_top_genes=n)
        hv = a.var["highly_variable"].to_numpy()
        kept = int((hv & is_c).sum())
        res["hvg"][f"{flavour}_{n}"] = {"flavour": flavour, "n_top_genes": n, "cytoplasmic_kept": kept, "cytoplasmic_removed": int(is_c.sum()) - kept}
        print(f"[{time.time()-t0:4.0f}s] {flavour:12s} {n:5d}: keeps {kept} of {is_c.sum()} cytoplasmic ribosomal genes", flush=True)
a = logn.copy(); sc.pp.highly_variable_genes(a, n_top_genes=2000); a = a[:, a.var.highly_variable].copy()
sc.pp.scale(a, max_value=10); a.X = np.nan_to_num(a.X); sc.tl.pca(a, n_comps=50); sc.pp.neighbors(a, n_neighbors=15, random_state=0)
for r in (0.1, 0.2, 0.5, 1.0, 1.5, 2.0):
    sc.tl.leiden(a, resolution=r, key_added="l", random_state=0, flavor="igraph", n_iterations=2, directed=False)
    cl = a.obs["l"].to_numpy()
    ari4 = adjusted_rand_score(labels, cl); ari_mem = adjusted_rand_score(y, cl)
    best_f1 = max(f1_score(y, (cl == c).astype(int)) for c in np.unique(cl))
    res["leiden"][str(r)] = {"n_clusters": int(len(np.unique(cl))), "ari_four_labels": round(float(ari4), 3), "ari_memory_vs_rest": round(float(ari_mem), 3), "best_cluster_f1_memory": round(float(best_f1), 3)}
    print(f"[{time.time()-t0:4.0f}s] leiden {r}: {len(np.unique(cl))} clusters, ARI four labels {ari4:.3f}, memory ARI {ari_mem:.3f}, best cluster F1 {best_f1:.3f}", flush=True)
res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open("results/hvg_flavours_leiden.json", "w"), indent=2); print("wrote results/hvg_flavours_leiden.json")
