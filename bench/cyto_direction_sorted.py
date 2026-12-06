"""T-B7: every cytoplasmic ribosomal-protein gene across the four bead-sorted CD4+ populations, with its
direction in memory.

Loads the four Zheng et al. 2017 sorted CD4+ populations (10x hg19 filtered matrices), log-normalises to
10,000 counts per cell, and for each of the 89 HGNC cytoplasmic ribosomal-protein genes gives the mean
log expression and detection fraction per population, the Welch t of memory against the other three
populations pooled, and the direction (rising or falling in memory). Writes a JSON record, a Markdown
table for the supplement and a heatmap of row-standardised means with the direction marked.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/cyto_direction_sorted.py
Out: results/attribution_de/cyto_direction_sorted.json, paper/media/v15/SFig6.png, scratch table
"""
import json, os, sys
import numpy as np
import scanpy as sc
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.expanduser("~/Dev/deepmapper/data/cd4")
POPS = [("memory_t", "Memory"), ("naive_t", "Naive"), ("cd4_t_helper", "Helper"), ("regulatory_t", "Regulatory")]
CYTO = [g for g in open("data/rev1201/cyto_ribo_hgnc.txt").read().split()]
OUT = "results/attribution_de/cyto_direction_sorted.json"
TAB = "/private/tmp/claude-501/-Users-tansel-Dev-HW-and-Foundation/0110eef8-cb70-4ec3-b75e-9ecd45f5a2e5/scratchpad/table_s17.md"
FIG = "paper/media/v15/SFig6"

ads = {}
for d, lab in POPS:
    a = sc.read_10x_mtx(f"{D}/{d}/filtered_matrices_mex/hg19", var_names="gene_symbols")
    a.var_names_make_unique()
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    ads[lab] = a
    print(lab, a.shape, flush=True)
genes = [g for g in CYTO if all(g in a.var_names for a in ads.values())]
missing = sorted(set(CYTO) - set(genes))
mem = np.asarray(ads["Memory"][:, genes].X.todense())
rest = np.vstack([np.asarray(ads[l][:, genes].X.todense()) for l in ("Naive", "Helper", "Regulatory")])
t = np.nan_to_num(stats.ttest_ind(mem, rest, axis=0, equal_var=False).statistic, nan=0.0)
rows = []
for j, g in enumerate(genes):
    det_any = max(float((np.asarray(a[:, g].X.todense()) > 0).mean()) for a in ads.values())
    r = {"gene": g, "welch_t_memory_vs_rest": round(float(t[j]), 2),
         "direction_in_memory": ("rising" if t[j] > 0 else "falling") if det_any >= 0.01 else "not detected"}
    for lab, a in ads.items():
        col = np.asarray(a[:, g].X.todense()).ravel()
        r[f"mean_{lab}"] = round(float(col.mean()), 3); r[f"detected_{lab}"] = round(float((col > 0).mean()), 3)
    rows.append(r)
rows.sort(key=lambda r: -r["welch_t_memory_vs_rest"])
n_up = sum(r["direction_in_memory"] == "rising" for r in rows)
n_dn = sum(r["direction_in_memory"] == "falling" for r in rows)
n_nd = sum(r["direction_in_memory"] == "not detected" for r in rows)
res = {"populations": {lab: int(a.n_obs) for lab, a in ads.items()}, "n_genes": len(genes), "missing_from_hg19": missing,
       "n_rising_in_memory": n_up, "n_falling_in_memory": n_dn, "n_not_detected": n_nd,
       "not_detected": [r["gene"] for r in rows if r["direction_in_memory"] == "not detected"], "genes": rows}
json.dump(res, open(OUT, "w"), indent=2)
with open(TAB, "w") as fh:
    fh.write("| Gene | Memory | Naive | Helper | Regulatory | Welch t, memory against the rest | Direction in memory |\n|---|---|---|---|---|---|---|\n")
    for r in rows:
        fh.write(f"| {r['gene']} | {r['mean_Memory']:.2f} | {r['mean_Naive']:.2f} | {r['mean_Helper']:.2f} | {r['mean_Regulatory']:.2f} | {r['welch_t_memory_vs_rest']:+.1f} | {r['direction_in_memory']} |\n")
M = np.array([[r[f"mean_{lab}"] for lab, _ in [(l, 0) for _, l in POPS]] for r in rows])
Z = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
fig, ax = plt.subplots(figsize=(5.2, 14), layout="constrained")
im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-1.8, vmax=1.8)
ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in POPS], fontsize=9)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["gene"] for r in rows], fontsize=6.2, fontstyle="italic")
for i, r in enumerate(rows):
    mark = {"rising": ("+", "#C44E52"), "falling": ("−", "#0072B2"), "not detected": ("nd", "#9A9A9A")}[r["direction_in_memory"]]
    ax.text(3.62, i, mark[0], fontsize=7, va="center", ha="left", color=mark[1])
ax.set_xlim(-0.5, 3.9)
ax.set_title(f"89 cytoplasmic ribosomal-protein genes,\nfour sorted CD4+ populations ({n_up} rise in memory, {n_dn} fall, {n_nd} not detected)", fontsize=9.5)
cb = fig.colorbar(im, ax=ax, shrink=0.3, pad=0.02); cb.set_label("mean log expression, standardised within gene", fontsize=8)
for e in (".png", ".pdf"):
    fig.savefig(FIG + e, dpi=300, bbox_inches="tight")
print("rising", n_up, "falling", n_dn, "not detected", res["not_detected"], "missing", missing, "wrote", OUT, FIG, TAB)
