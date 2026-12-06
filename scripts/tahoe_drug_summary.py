"""Extract named SW480 drug contrasts and emit per-gene summaries only.

This is the replication the snoRNA host result needs. That result says lncRNAs
hosting a snoRNA rise under bortezomib at 0.605 against a matched null of
0.212, and that it is absent under dexamethasone, fedratinib and tofacitinib.
Bortezomib is also the only one of those four with plate-matched controls and
eight times the cells, so specific-to-the-drug and
specific-to-the-best-controlled-contrast are aliased. A second proteasome
inhibitor built the same way separates them.

Tahoe carries two entries on SW480, Ixazomib (PSMB5, 11,546 cells) and
Ixazomib citrate (PSMB1/2/5, 13,511), which are the same agent as free acid and
as salt. Both are run: they are not independent biology, but they are
independent extractions and wells, so agreement between them is a floor on
how much of any effect is handling.

THIS SCRIPT DELIBERATELY DOES NOT TEST ANYTHING. It writes gene names, the
vehicle mean, the treated mean and the difference, which is all the class test
consumes. The test itself runs on the laptop against bioask.interpret, so the
snoRNA host definition and the matched null stay in one implementation rather
than being copied here and drifting, which has already happened once.

Controls are drawn per-plate in proportion to the treated cells' plates, the
same construction as the bortezomib payload. That is the point of re-extracting
drugs that already have a payload: the dexamethasone, fedratinib and
tofacitinib payloads were built as a flat draw because the vehicle cache
carried no plate labels, so every plate-matched contrast so far has been a
proteasome inhibitor. Until a non-proteasome drug is built the same way,
specific-to-the-drug and specific-to-the-design stay aliased.

Drugs are given on the command line.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import pyarrow.compute as pc
from scipy import sparse

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CELL_LINE, CTRL = "CVCL_0546", "DMSO_TF"
DRUGS = sys.argv[1:] or ["Ixazomib", "Ixazomib citrate"]
t0 = time.time()
def log(m): print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)

gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
genes = gm.gene_symbol.to_numpy().astype(str)
P = len(genes)
log(f"{P:,} genes in the vocabulary")

d = pds.dataset(f"{ROOT}/data", format="parquet")
filt = (pc.field("cell_line_id") == CELL_LINE) & pc.field("drug").isin(DRUGS + [CTRL])
ri, rj, rv, lab, plates = [], [], [], [], []
n = 0
for bi, batch in enumerate(d.to_batches(columns=["genes","expressions","drug","plate"],
                                        filter=filt)):
    if batch.num_rows == 0:
        continue
    for g, e, dr, p in zip(batch.column("genes").to_pylist(),
                           batch.column("expressions").to_pylist(),
                           batch.column("drug").to_pylist(),
                           batch.column("plate").to_pylist()):
        cc = [tok2col[t] for t in g if t in tok2col]
        vv = [v for t, v in zip(g, e) if t in tok2col]
        ri.extend([n]*len(cc)); rj.extend(cc); rv.extend(vv)
        lab.append(dr); plates.append(p); n += 1
    if bi % 4000 == 0:
        log(f"batch {bi}: {n:,} cells")
log(f"extracted {n:,} cells")

X = sparse.csr_matrix((np.array(rv, dtype=np.float32),
                       (np.array(ri), np.array(rj))), shape=(n, P))
lab = np.array(lab, dtype=object); plates = np.array(plates, dtype=object)
del ri, rj, rv

tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
Xn = sparse.diags(1e4/tot) @ X
Xn.data = np.log1p(Xn.data)

rng = np.random.default_rng(0)
out = {}
for drug in DRUGS:
    ti = np.where(lab == drug)[0]
    if len(ti) == 0:
        log(f"{drug}: no cells, skipped"); continue
    keep = []
    for p in np.unique(plates[ti]):
        ci = np.where((lab == CTRL) & (plates == p))[0]
        want = int((plates[ti] == p).sum())
        if len(ci):
            keep.append(rng.choice(ci, min(want, len(ci)), replace=False))
    if not keep:
        log(f"{drug}: no plate-matched controls, skipped"); continue
    ci = np.concatenate(keep)
    ma = np.asarray(Xn[ci].mean(axis=0)).ravel()
    mb = np.asarray(Xn[ti].mean(axis=0)).ravel()
    tag = drug.lower().replace(" ", "_")
    np.savez_compressed(f"{OUTD}/{tag}_sw480_summary.npz",
                        genes=genes, mean_a=ma, mean_b=mb, delta=(mb-ma),
                        n_treated=len(ti), n_control=len(ci),
                        plates=np.unique(plates[ti]).astype(str))
    log(f"{drug}: {len(ti):,} treated, {len(ci):,} plate-matched control, "
        f"{len(np.unique(plates[ti]))} plates -> {tag}_sw480_summary.npz")
    out[drug] = {"n_treated": int(len(ti)), "n_control": int(len(ci)),
                 "plates": [str(x) for x in np.unique(plates[ti])]}
json.dump(out, open(f"{OUTD}/ixazomib_extraction.json", "w"), indent=2)
log("done")
