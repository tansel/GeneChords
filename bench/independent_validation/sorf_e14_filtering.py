"""E14, stage 2: how much of what ribosomes translate does a standard single-cell pipeline remove?

Registered in results/sorf/PREREG.md ("E14", 23 November 2026) before any count. Translated genes come from stage 1
(riboseq_e8/e14_export_translated.py, E8 call rule). Data and filters are E6's: the three SMART-seq2 T-cell cohorts,
paired with the CD8 calls, and the SW480 bortezomib plate-matched cells, paired with the SW480 calls.

Each gene is charged to the first standard-pipeline step that removes it:
  absent         not in the dataset's gene list (counted on v45 genes)
  under_3_cells  after cells with at least 200 genes, detected in fewer than 3 cells
  not_variable   outside the 2,000 most variable genes (Scanpy flavour "seurat", log values)
  mt_or_ribo     MT- or RPL/RPS gene (E6's pattern, on the symbol)
  kept           survives the standard pipeline
Beside the chain: E6's minimal filter (detected in at least 1% of cells) and a coding-only filter.

Test, per class, caller and dataset: among genes of the class detected in at least 1% of cells, the fraction of
translated genes the standard pipeline keeps, against untranslated genes of the same class matched on 20 quantile bins
of mean log-normalised expression (an empty bin widens to its neighbours, then to the whole class). 10,000 draws,
seed 20261123, two-sided empirical p, central 95% interval. Primary: non-coding, RiboCode.

Run on gpucampus1 in the deepmapper env, from /media/tansel/PHEAVEN2/GeneChords, after stage 1:
  ~/miniconda3/envs/deepmapper/bin/python bench/independent_validation/sorf_e14_filtering.py
Out: results/sorf/sorf_e14_filter_translated.json
"""
import json, os, re, sys, time
import numpy as np
import scanpy as sc
from anndata import AnnData
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import lncrna_replication_xcohort as x  # noqa: E402
import sorf_e6_filtering as e6  # noqa: E402  (E6 classes; its main() is not run)

R = f"{ROOT}/results/sorf"
OUT = f"{R}/sorf_e14_filter_translated.json"
SEED, N_DRAWS, N_BINS = 20261123, 10_000, 20
STEPS = ["under_3_cells", "not_variable", "mt_or_ribo", "kept"]
MTRB = e6.MTRB
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


S1 = json.load(open(f"{R}/e14_translated_genes.json"))
GTYPE, GNAME = S1["gene_type"], S1["gene_name"]
SYM2ID = {s: set(v) for s, v in S1["sym2id"].items()}
E4MAP = {s: set(v) for s, v in S1["e4map"].items()}
TRANSLATED = {c: {k: set(S1["cohorts"][c][k]) for k in ("ribocode", "ribotricer")} for c in S1["cohorts"]}
HOSTS = set(json.load(open(f"{R}/sorf_e13_snohost_class.json"))["primary_hosts"])
E12B = json.load(open(f"{R}/sorf_e12b_pepquery.json"))["cohorts"]["cd8"]["genes_hit"]
E12B_GENES = {g.upper() for k in ("chord", "universe") for g in E12B[k]}
NAMED = ["MT-RNR1", "MT-RNR2"]
# Leads named after the registered run (23 November 2026), reported per gene; they enter no test.
CANDIDATES = {"PCED1B-AS1", "GAS5", "PRKCQ-AS1", "TRG-AS1", "C1RL-AS1", "MALAT1", "MT-RNR1", "MT-RNR2",
              "ENTPD1-AS1", "C10ORF95-AS1", "CCZ1P1", "ENSG00000289850", "THUMPD3-AS1", "SNHG8", "SNHG5",
              "LRRC75A-AS1", "SNHG29", "DLGAP1-AS1", "MSC-AS1", "NEAT1"}


def ids_of(name):
    if name.startswith("ENSG"):
        return {name.split(".")[0]}
    return E4MAP.get(name) or SYM2ID.get(name.upper(), set())


def klass_of_ids(ids):
    if not ids:
        return "unmapped"
    return "coding" if any(GTYPE.get(i) == "protein_coding" for i in ids) else "noncoding"


def chain(ad):
    """Per dataset gene: the step that removes it, minimal-filter flag and mean expression."""
    names = np.asarray(ad.var_names).astype(str)
    det = np.asarray((ad.X > 0).mean(0)).ravel()
    mean = np.asarray(ad.X.mean(0)).ravel()
    a = ad.copy()
    sc.pp.filter_cells(a, min_genes=200)
    ncell = np.asarray((a.X > 0).sum(0)).ravel()
    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat")
    hv = set(a.var_names[a.var["highly_variable"].to_numpy()])
    step = []
    for g, n in zip(names, ncell):
        sym = g if not g.startswith("ENSG") else (GNAME.get(g.split(".")[0]) or g)
        if n < 3:
            step.append("under_3_cells")
        elif g not in hv:
            step.append("not_variable")
        elif MTRB.match(sym):
            step.append("mt_or_ribo")
        else:
            step.append("kept")
    return names, np.array(step), det >= 0.01, mean


def counts(mask, step, minimal):
    out = {"n": int(mask.sum()), "kept_minimal": int((mask & minimal).sum())}
    for s in STEPS:
        out[s] = int((mask & (step == s)).sum())
    return out


def matched_test(trans, cls_mask, minimal, kept, mean, rng):
    """Fraction kept among translated genes against matched untranslated genes of the class, all detected in 1%."""
    base = cls_mask & minimal
    t_idx, u_idx = np.where(base & trans)[0], np.where(base & ~trans)[0]
    if len(t_idx) == 0 or len(u_idx) == 0:
        return {"n_translated": int(len(t_idx)), "n_untranslated": int(len(u_idx)), "note": "empty arm"}
    edges = np.quantile(mean[base], np.linspace(0, 1, N_BINS + 1)[1:-1])
    b = np.searchsorted(edges, mean, side="right")
    pools = {k: u_idx[b[u_idx] == k] for k in range(N_BINS)}
    levels = {"bin": 0, "neighbours": 0, "class": 0}
    groups = {}
    for i in t_idx:
        k = int(b[i])
        if len(pools[k]):
            key, levels["bin"] = ("b", k), levels["bin"] + 1
        else:
            nb = np.concatenate([pools.get(k - 1, u_idx[:0]), pools.get(k + 1, u_idx[:0])])
            if len(nb):
                key, levels["neighbours"] = ("n", k), levels["neighbours"] + 1
                pools[("n", k)] = nb
            else:
                key, levels["class"] = ("c",), levels["class"] + 1
                pools[("c",)] = u_idx
        groups[key] = groups.get(key, 0) + 1
    null_kept = np.zeros(N_DRAWS)
    for key, n in sorted(groups.items(), key=str):
        pool = pools[key[1]] if key[0] == "b" else pools[key]
        draw = rng.integers(0, len(pool), size=(N_DRAWS, n), dtype=np.int32)
        null_kept += kept[pool][draw].sum(1)
    null = null_kept / len(t_idx)
    obs = float(kept[t_idx].mean())
    p = min(1.0, 2 * min((null >= obs).sum() + 1, (null <= obs).sum() + 1) / (N_DRAWS + 1))
    lo, hi = np.quantile(null, [0.025, 0.975])
    return {"n_translated": int(len(t_idx)), "n_untranslated": int(len(u_idx)), "observed_kept": obs,
            "null_mean": float(null.mean()), "null_central95": [float(lo), float(hi)],
            "p_two_sided": float(p), "ratio": float(obs / null.mean()) if null.mean() else None,
            "matching_levels": levels,
            "reading": "below" if obs < lo else ("above" if obs > hi else "inside")}


def run_dataset(ad, cohort, label, rng):
    names, step, minimal, mean = chain(ad)
    ids = [ids_of(g) for g in names]
    cls = np.array([klass_of_ids(i) for i in ids])
    present = set().union(*ids)
    kept = step == "kept"
    out = {"cohort_calls": cohort, "n_cells": int(ad.n_obs), "n_genes": int(ad.n_vars),
           "unmapped_genes": int((cls == "unmapped").sum()), "callers": {}}
    for caller in ("ribocode", "ribotricer"):
        T = TRANSLATED[cohort][caller]
        trans = np.array([bool(i & T) for i in ids])
        res = {}
        for k in ("noncoding", "coding"):
            m = cls == k
            v45_trans = {g for g in T if (GTYPE.get(g) == "protein_coding") == (k == "coding")}
            res[k] = {
                "translated": dict(counts(m & trans, step, minimal), absent=len(v45_trans - present),
                                   v45_translated=len(v45_trans)),
                "untranslated": counts(m & ~trans, step, minimal),
                "coding_only_filter_keeps_translated": int((m & trans).sum()) if k == "coding" else 0,
                "test": matched_test(trans, m, minimal, kept, mean, rng)}
        out["callers"][caller] = res
        log(f"{label} {caller}: non-coding translated {res['noncoding']['translated']['n']} "
            f"(kept {res['noncoding']['translated']['kept']}), test {res['noncoding']['test'].get('reading')}")
    syms = np.array([g if not g.startswith("ENSG") else (GNAME.get(g.split(".")[0]) or g) for g in names])
    upper = np.char.upper(syms.astype(str))
    e6cls = np.array([e6.gene_class(s) for s in syms])
    # Per-gene status, added 23 November 2026 after the registered run; output only, the tests are unchanged.
    tr_any = {c: np.array([bool(i & TRANSLATED[cohort][c]) for i in ids]) for c in ("ribocode", "ribotricer")}
    out["per_gene"] = {
        str(names[j]): {"symbol": str(syms[j]), "ids": sorted(ids[j]), "class": str(cls[j]),
                        "step": str(step[j]), "minimal": bool(minimal[j]),
                        "ribocode": bool(tr_any["ribocode"][j]), "ribotricer": bool(tr_any["ribotricer"][j])}
        for j in np.where(tr_any["ribocode"] | tr_any["ribotricer"] | np.isin(upper, list(CANDIDATES)))[0]}
    out["candidates"] = {g: (out["per_gene"][str(names[upper == g][0])] if (upper == g).any() else "absent")
                         for g in sorted(CANDIDATES)}
    out["descriptive"] = {
        "transcode_lncRNA_peptide_support": counts(e6cls == "lncRNA, peptide support", step, minimal),
        "e12b_cd8_confident_peptide_genes": counts(np.isin(upper, list(E12B_GENES)), step, minimal),
        "e13_primary_snorna_hosts": counts(np.array([bool(i & HOSTS) for i in ids]), step, minimal),
        "named": {g: ({"step": str(step[upper == g][0]), "minimal": bool(minimal[upper == g][0])}
                      if (upper == g).any() else "absent") for g in NAMED}}
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {"task": "E14: what standard filtering removes from the genes ribosomes translate",
           "prereg": "results/sorf/PREREG.md, E14 (23 November 2026)", "seed": SEED, "n_draws": N_DRAWS,
           "n_bins": N_BINS, "steps": ["absent"] + STEPS, "datasets": {}}
    for c in x.COHORTS:
        X, sym, _ = x.load(c)
        ad = AnnData(X=X.astype(np.float32))
        ad.var_names = [str(s) for s in sym]
        ad.var_names_make_unique()
        res["datasets"][c] = run_dataset(ad, "cd8", c, rng)

    z = np.load(f"{R}/e6_tahoe_meta_plain.npz")  # as E6
    genes, y, plates = z["genes"].astype(str), z["y"].astype(int), z["plates"].astype(str)
    X = sparse.load_npz(f"{e6.CACHE2}_X.npz")
    r0 = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cc = np.where((y == 0) & (plates == p))[0]
        if len(cc):
            keep.append(r0.choice(cc, min(int((plates[pos] == p).sum()), len(cc)), replace=False))
    sel = np.sort(np.concatenate(keep))
    X = X[sel].tocsr().astype(np.float32)
    tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
    X = sparse.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data)
    ad = AnnData(X=X.tocsr())
    ad.var_names = list(genes)
    ad.var_names_make_unique()
    res["datasets"]["SW480_bortezomib"] = run_dataset(ad, "sw480", "SW480 bortezomib", rng)

    tc = ["GSE99254_NSCLC", "GSE98638_HCC", "GSE108989_CRC"]
    rd = lambda d: res["datasets"][d]["callers"]["ribocode"]["noncoding"]["test"].get("reading")
    below = sum(rd(d) == "below" for d in tc) >= 2 and rd("SW480_bortezomib") == "below"
    above = sum(rd(d) == "above" for d in tc) >= 2 and rd("SW480_bortezomib") == "above"
    res["primary_reading"] = ("removed more often than matched untranslated genes" if below else
                              "removed less often than matched untranslated genes" if above else
                              "removed as often as untranslated genes of the same abundance")
    json.dump(res, open(OUT, "w"), indent=1)
    log(f"primary reading: {res['primary_reading']}")
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
