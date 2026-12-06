"""E6 of the micropeptides plan: how many genes with translation evidence does a
standard single-cell pipeline keep, against a minimal detection filter?

Standard: cells with at least 200 genes, genes in at least 3 cells, then the 2,000
most variable genes (Scanpy, flavor "seurat" on log values; seurat_v3 needs
scikit-misc, which the deepmapper env lacks), then mitochondrial (MT-) and
ribosomal-protein (RPL, RPS) genes removed. Minimal: genes detected in at least
1% of cells. For each gene class the table gives how many genes each pipeline
keeps.

Classes come from results/sorf/sorf_gene_evidence.tsv.gz (TransCODE, by symbol):
  lncRNA, peptide support     lncRNA genes with any Phase 1 peptide tier
  lncRNA, Ribo-seq ORF        lncRNA genes with a Phase 1 or Phase 2 ORF
  lncRNA, no evidence
  coding, upstream ORF        protein-coding genes with a uORF or uoORF
  coding, no UTR ORF
plus the chord sets (T-cell E2 primary, cancer E1 primary and E10a k60).

Datasets: the three SMART-seq2 T-cell cohorts (lncrna_replication_xcohort.load)
and the SW480 bortezomib contrast on plate-matched cells (Tahoe cache, as E1).

Run (gpucampus1, from /media/tansel/PHEAVEN2/GeneChords), first re-saving the
Tahoe meta arrays without pickles in the tahoe env:
  ~/miniconda3/envs/tahoe/bin/python -c "import numpy as np; z=np.load('cache/CVCL_0546_bortezomib_v2_meta.npz',
      allow_pickle=True); np.savez('results/sorf/e6_tahoe_meta_plain.npz', genes=z['genes'].astype(str),
      y=z['y'].astype(int), plates=z['plates'].astype(str))"
  ~/miniconda3/envs/deepmapper/bin/python bench/independent_validation/sorf_e6_filtering.py
Out: results/sorf/sorf_e6_filtering.json
"""
import gzip, json, os, re, sys, time
import numpy as np
import scanpy as sc
from anndata import AnnData
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import lncrna_replication_xcohort as x  # noqa: E402

R = f"{ROOT}/results/sorf"
CACHE2 = f"{ROOT}/cache/CVCL_0546_bortezomib_v2"
MTRB = re.compile(r"^(MT-|RPL\d|RPS\d|RPLP|RPSA)", re.I)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def load_evidence():
    ev = {}
    with gzip.open(f"{R}/sorf_gene_evidence.tsv.gz", "rt") as fh:
        cols = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = dict(zip(cols, line.rstrip("\n").split("\t")))
            s = r["symbol"].upper()
            prev = ev.get(s)
            if prev and prev["via"] == "gencode" and r["via"] != "gencode":
                continue
            ev[s] = r
    return ev


EV = load_evidence()


def gene_class(sym):
    r = EV.get(sym.upper())
    if not r:
        return "unmapped"
    lnc = r["gene_type"] == "lncRNA" or "long non-coding" in r["hgnc_locus_type"]
    if lnc:
        if r["peptide_any"] == "1":
            return "lncRNA, peptide support"
        return "lncRNA, Ribo-seq ORF" if r["riboseq_any"] == "1" else "lncRNA, no evidence"
    if r["gene_type"] == "protein_coding":
        return "coding, upstream ORF" if r["up_riboseq"] == "1" else "coding, no UTR ORF"
    return "other"


def compare(ad, sets, label):
    """ad: log-normalised AnnData over all cells and genes of one dataset."""
    syms = np.asarray(ad.var_names).astype(str)
    det = np.asarray((ad.X > 0).mean(0)).ravel()
    minimal = det >= 0.01
    a = ad.copy()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat")
    hv = set(a.var_names[a.var["highly_variable"].to_numpy()])
    standard = np.array([(g in hv) and not MTRB.match(g) for g in syms])
    cls = np.array([gene_class(g) for g in syms])
    out = {"n_cells": int(ad.n_obs), "n_genes": int(ad.n_vars),
           "kept_minimal": int(minimal.sum()), "kept_standard": int(standard.sum()), "classes": {}}
    for c in sorted(set(cls)):
        m = cls == c
        out["classes"][c] = {"n": int(m.sum()), "minimal": int((m & minimal).sum()),
                             "standard": int((m & standard).sum())}
    for name, genes in sets.items():
        gs = {g.upper() for g in genes}
        m = np.array([g.upper() in gs for g in syms])
        out["classes"][f"set: {name}"] = {"n": int(m.sum()), "minimal": int((m & minimal).sum()),
                                          "standard": int((m & standard).sum()),
                                          "standard_genes": sorted(syms[m & standard].tolist())}
    log(f"{label}: {ad.n_obs} cells, minimal keeps {out['kept_minimal']}, standard {out['kept_standard']}")
    for c, v in out["classes"].items():
        log(f"   {c:<34} n={v['n']:<6} minimal {v['minimal']:<6} standard {v['standard']}")
    return out


def main():
    res = {"task": "E6 micropeptides: genes with translation evidence kept by standard and minimal filtering",
           "standard": "min_genes 200, min_cells 3, 2,000 HVG (scanpy flavor seurat), MT- and RPL/RPS removed",
           "minimal": "detected in at least 1% of cells", "datasets": {}}
    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    for c in x.COHORTS:
        X, sym, typ = x.load(c)
        ad = AnnData(X=X.astype(np.float32))
        ad.var_names = [str(s) for s in sym]
        ad.var_names_make_unique()
        res["datasets"][c] = compare(ad, {"T-cell E2 primary": e2["primary_set_2of3"]}, c)

    # The cache's meta file is pickled under numpy 2 (tahoe env); this env has numpy 1,
    # so the arrays are re-saved unpickled first by the one-liner in the run notes.
    z = np.load(f"{R}/e6_tahoe_meta_plain.npz")
    genes, y, plates = z["genes"].astype(str), z["y"].astype(int), z["plates"].astype(str)
    X = sparse.load_npz(f"{CACHE2}_X.npz")
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cc = np.where((y == 0) & (plates == p))[0]
        if len(cc):
            keep.append(rng.choice(cc, min(int((plates[pos] == p).sum()), len(cc)), replace=False))
    sel = np.sort(np.concatenate(keep))
    X = X[sel].tocsr().astype(np.float32)
    tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
    X = sparse.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data)
    ad = AnnData(X=X.tocsr())
    ad.var_names = list(genes)
    ad.var_names_make_unique()
    e1 = json.load(open(f"{ROOT}/results/tahoe_noncoding_members.json"))
    e10a = json.load(open(f"{ROOT}/results/tahoe_coding_members.json"))
    res["datasets"]["SW480_bortezomib"] = compare(
        ad, {"cancer E1 non-coding primary": e1["primary_set_2of3"],
             "cancer E10a coding k60": e10a["primary_k60_2of3"]}, "SW480 bortezomib")
    os.makedirs(R, exist_ok=True)
    json.dump(res, open(f"{R}/sorf_e6_filtering.json", "w"), indent=1)
    log(f"wrote {R}/sorf_e6_filtering.json")


if __name__ == "__main__":
    main()
