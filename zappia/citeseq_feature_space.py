"""T-B4: the CITE-seq and sorted feature spaces against GENCODE v50, the biotype of the prefix-set genes,
the rRNA-class genes, and the prefix-set and cytoplasmic genes a 2,000-gene highly variable selection
removes in the CITE-seq CD4+ cells.

Coverage follows zappia/biotype_coverage.py (fraction of each GENCODE v50 biotype's symbols present in a
reference's feature list). The CITE-seq reference is the Hao 3' RNA feature list (GRCh38); the sorted
reference is the Zheng hg19 feature list from the cached matrix. The highly variable selection uses the
same call as zappia/hao_citeseq_test.py (scanpy default flavour, 2,000 genes, log-normalised), on all
21,455 labelled CD4+ cells at once, as the sorted count of results/hvg_ribosomal_cyto.json was made.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/citeseq_feature_space.py
Out: zappia/citeseq_feature_space.json
"""
import collections, json, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/tansel/Dev/bioask")
from bioask import loci
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import hao_citeseq_test as H
import scanpy as sc
from anndata import AnnData

BIOTYPES = ["protein_coding", "lncRNA", "processed_pseudogene", "unprocessed_pseudogene",
            "transcribed_unprocessed_pseudogene", "snoRNA", "snRNA", "miRNA", "misc_RNA", "rRNA", "Mt_rRNA", "rRNA_pseudogene"]
t0 = time.time()
loci._load()
by_bt = collections.defaultdict(set); bt_of = {}
for g in loci._G:
    if g["name"]:
        by_bt[g["biotype"]].add(g["name"]); bt_of.setdefault(g["name"], g["biotype"])
hao_genes = np.array([l.split("\t")[1] for l in __import__("gzip").open(H.DATA / "GSM5008737_RNA_3P-features.tsv.gz", "rt").read().splitlines()])
zheng_genes = np.array([str(g) for g in np.load(HERE.parent / "cache" / "cd4_sanity_input.npz", allow_pickle=True)["genes"]])
U = {"CITE-seq (Hao, GRCh38)": set(hao_genes.tolist()), "sorted (Zheng, hg19)": set(zheng_genes.tolist())}
out = {"gencode": "v50 via bioask.loci", "universe_sizes": {k: len(v) for k, v in U.items()}, "coverage": {}}
for b in BIOTYPES:
    s = by_bt.get(b, set()); row = {"n_in_gencode": len(s)}
    for k, u in U.items():
        n = len(s & u); row[k] = {"n": n, "pct": round(100 * n / max(len(s), 1), 1)}
    out["coverage"][b] = row
    print(f"{b:36s} {len(s):6d} " + " ".join(f"{row[k]['n']:6d} {row[k]['pct']:5.1f}%" for k in U))
rr = {b: len(by_bt.get(b, set())) for b in ("rRNA", "Mt_rRNA", "rRNA_pseudogene")}
rr_all = set().union(*[by_bt.get(b, set()) for b in ("rRNA", "Mt_rRNA", "rRNA_pseudogene")])
out["rRNA_class"] = {"counts_by_biotype": rr, "n_union": len(rr_all),
                     "in_reference": {k: sorted(rr_all & u) for k, u in U.items()},
                     "MT-RNR1_MT-RNR2_present": {k: [g for g in ("MT-RNR1", "MT-RNR2") if g in u] for k, u in U.items()}}
print("rRNA class", out["rRNA_class"])
pre = [g for g in hao_genes if H.RIBO.match(g)]
cnt = collections.Counter(bt_of.get(g, "not in GENCODE v50 by symbol") for g in pre)
out["prefix_set_in_citeseq"] = {"n": len(pre), "biotypes": dict(cnt), "not_in_gencode": [g for g in pre if g not in bt_of],
                                "non_protein_coding": {g: bt_of[g] for g in pre if g in bt_of and bt_of[g] != "protein_coding"}}
print("prefix set in CITE-seq:", len(pre), dict(cnt), out["prefix_set_in_citeseq"]["non_protein_coding"], out["prefix_set_in_citeseq"]["not_in_gencode"])
cyto = set(open(HERE.parent / "data/rev1201/cyto_ribo_hgnc.txt").read().split())
cyto_in = [g for g in hao_genes if g in cyto]
print("cyto in CITE-seq", len(cyto_in), "missing", sorted(cyto - set(hao_genes.tolist())))
X, genes, lab = H.load()
ad = AnnData(X=X); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
ad.var_names = genes; ad.var_names_make_unique()
sc.pp.highly_variable_genes(ad, n_top_genes=2000)
hv = set(ad.var_names[ad.var["highly_variable"].to_numpy()].tolist())
out["hvg_2000_all_cells"] = {"n_cells": int(X.shape[0]), "prefix_set": {"n": len(pre), "outside_hvg": sum(g not in hv for g in pre), "inside_hvg": sorted(g for g in pre if g in hv)},
                             "cytoplasmic_89": {"n": len(cyto_in), "outside_hvg": sum(g not in hv for g in cyto_in), "inside_hvg": sorted(g for g in cyto_in if g in hv)}}
print("HVG:", out["hvg_2000_all_cells"])
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(HERE / "citeseq_feature_space.json", "w"), indent=2); print("wrote", out["seconds"], "s")
