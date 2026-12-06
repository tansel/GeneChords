"""The capture profile of this chemistry, as a file rather than a lab note.

Methods 4.2 states the profile and Section 2.2 builds its whole argument on
it, but the numbers existed only in PROVENANCE.md: no result file, no script.
A reviewer asking where 2.6% comes from could be shown a note. This regenerates
every figure in that paragraph from the cells it was measured on.

The cell set is the full CVCL_0546 bortezomib extraction, 147,219 SW480 cells,
treated and vehicle together, which is what the original measurement used.
Fractions are of TOTAL COUNTS across that set, not per-cell means, because the
claim is about where the sequencing went.
"""
import json

import numpy as np
from scipy import sparse

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"

z = np.load(f"{V2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str)
X = sparse.load_npz(f"{V2}_X.npz").tocsc()
n_cells, n_genes = X.shape
total = float(X.sum())
print(f"{n_cells:,} SW480 cells, {n_genes:,} genes, {total:,.0f} counts")

per_gene = np.asarray(X.sum(axis=0)).ravel()
detect = np.asarray((X > 0).sum(axis=0)).ravel() / n_cells

# THE DEFINITION MOVES THE NUMBER, so all three are recorded and the paper's
# is named. A bare RPL/RPS prefix admits 1,187 features, most of them
# pseudogenes, and gives 2.17%. The paper's 2.6% is the HGNC "ribosomal
# protein" name restricted to protein-coding genes, which is 179 features.
from bioask import genes as bg
nm, lg = {}, {}
for g in set(genes):
    r = bg.lookup(g)
    nm[g] = (r["name"] or "").lower()
    lg[g] = r["locus_group"]
ribo = np.array([("ribosomal protein" in nm[g]) and lg[g] == "protein-coding gene"
                 for g in genes])
ribo_alt = {
    "RPL/RPS prefix only": np.array([g.startswith(("RPL", "RPS")) for g in genes]),
    "RPL/RPS prefix and protein-coding": np.array(
        [g.startswith(("RPL", "RPS")) and lg[g] == "protein-coding gene"
         for g in genes])}
mito = np.array([g.startswith("MT-") for g in genes])

out = {
    "cell_set": "CVCL_0546 (SW480) bortezomib extraction, treated and vehicle",
    "n_cells": int(n_cells), "n_genes": int(n_genes),
    "total_counts": total,
    "ribosomal_protein": {
        "definition": "HGNC name contains 'ribosomal protein', protein-coding only",
        "n_genes": int(ribo.sum()),
        "pct_of_all_counts": round(100 * float(per_gene[ribo].sum() / total), 3)},
    "mitochondrial_MT_prefixed": {
        "n_genes": int(mito.sum()),
        "pct_of_all_counts": round(100 * float(per_gene[mito].sum() / total), 3)},
    # Which genes are counted moves this by 8.5-fold, because 19,631 of the
    # 62,710 are never seen in a single cell. The paper's 0.07% is the median
    # over genes detected at all, which is the meaningful denominator; the
    # median over the whole vocabulary is 0.008% and mostly measures how many
    # entries the vocabulary carries that this assay never touches.
    "median_gene_detection_pct": round(
        100 * float(np.median(detect[detect > 0])), 4),
    "median_detection_denominator": "genes detected in at least one cell",
    "median_over_all_genes_pct": round(100 * float(np.median(detect)), 4),
    "mean_gene_detection_pct": round(100 * float(detect.mean()), 4),
    "genes_detected_in_no_cell": int((detect == 0).sum()),
    "genes_detected_in_at_least_one_cell": int((detect > 0).sum()),
    "ribosomal_alternative_definitions": {
        k: {"n_genes": int(m.sum()),
            "pct_of_all_counts": round(100 * float(per_gene[m].sum() / total), 3)}
        for k, m in ribo_alt.items()},
    "top_transcripts": [],
}

order = np.argsort(-per_gene)[:12]
for i in order:
    out["top_transcripts"].append({
        "gene": str(genes[i]),
        "pct_of_all_counts": round(100 * float(per_gene[i] / total), 3),
        "detected_in_pct_of_cells": round(100 * float(detect[i]), 2)})

named = {}
for g in ("MALAT1", "MT-RNR1", "MT-RNR2", "NEAT1", "ACTB", "GAPDH"):
    w = np.where(genes == g)[0]
    if len(w):
        i = int(w[0])
        named[g] = {"pct_of_all_counts": round(100 * float(per_gene[i] / total), 3),
                    "detected_in_pct_of_cells": round(100 * float(detect[i]), 2)}
out["named_transcripts"] = named
three = sum(named[g]["pct_of_all_counts"] for g in ("MALAT1", "MT-RNR1", "MT-RNR2")
            if g in named)
out["MALAT1_MT-RNR1_MT-RNR2_combined_pct"] = round(three, 3)

print(f"\nribosomal-protein genes ({out['ribosomal_protein']['n_genes']}): "
      f"{out['ribosomal_protein']['pct_of_all_counts']}% of all counts")
print(f"MT- transcripts ({out['mitochondrial_MT_prefixed']['n_genes']}): "
      f"{out['mitochondrial_MT_prefixed']['pct_of_all_counts']}%")
print(f"median gene detected in {out['median_gene_detection_pct']}% of cells")
print(f"\n{'transcript':12s} {'% of counts':>12s} {'% of cells':>11s}")
for g, v in named.items():
    print(f"{g:12s} {v['pct_of_all_counts']:12.3f} {v['detected_in_pct_of_cells']:11.2f}")
print(f"{'three above':12s} {three:12.3f}")
print(f"\ntop transcripts by share of counts:")
for t in out["top_transcripts"][:8]:
    print(f"  {t['gene']:16s} {t['pct_of_all_counts']:6.3f}%  "
          f"in {t['detected_in_pct_of_cells']:6.2f}% of cells")

json.dump(out, open(f"{OUTD}/results/tahoe_chemistry_profile.json", "w"), indent=2)
print("\nwrote results/tahoe_chemistry_profile.json")
