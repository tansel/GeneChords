"""E4 of the micropeptides plan: do chord members carry more translation evidence
than matched non-coding genes that no chord selected?

Inputs (all on gpubox1 under ~/Dev/GeneChords):
  results/tahoe/tahoe_noncoding_members.json   E1, cancer candidates and universe
  results/sorf/tcell_lncrna_candidates.json     E2, T-cell candidates and universe
  results/sorf/sorf_random_orf_background.tsv.gz  E5, per-transcript sORF counts
  data/sorf/gencode_v45, gencode_v50            symbol to gene id bridge, lengths
  data/sorf/riboseq_orfs/phase1, data, phase2   TransCODE Ribo-seq ORF catalogues

Endpoints per gene (fixed in results/sorf/PREREG.md before this ran):
  peptide_any     a Phase 1 ORF of the gene has any peptide support tier
                  (peptidein, non-HLA, or HLA tier 1B or 2B). PRIMARY.
  peptide_nonhla  a Phase 1 ORF has non-HLA peptide support (peptidein non-HLA,
                  or Table S3). Stricter.
  riboseq_any     the gene has any Phase 1 or Phase 2 comprehensive ORF.
  sorf_excess     the gene's canonical transcript carries more any-start sORFs
                  than 95% of its dinucleotide shuffles (E5, any_p_ge < 0.05).
Phase 1 is also scored canonical-only: an ORF counts only if the gene's v45
Ensembl canonical transcript is among its compatible transcripts.

Matched null: for each candidate, a non-candidate from the same universe in the
same stratum of expression (quintile), canonical length (tercile) and biotype
class (lncRNA or other). An empty stratum widens by dropping biotype, then
length; widenings are counted. 10,000 draws. Reported per endpoint: observed
fraction, null mean and central 95%, the ratio, and a two-sided empirical p.

Standard library only. Run: python3 sorf_lookup.py
"""
import gzip, json, os, random, re, statistics, time
from collections import defaultdict

GC = os.path.expanduser("~/Dev/GeneChords")
D = f"{GC}/data/sorf"
R = f"{GC}/results/sorf"
N_DRAWS = 10_000
SEED = 20261021
PEP_ANY = {"0,128,0", "200,100,0", "30,100,200", "210,150,30", "210,190,80"}
PEP_NONHLA = {"0,128,0", "30,100,200"}
ENDPOINTS = ["peptide_any", "peptide_nonhla", "riboseq_any", "sorf_excess",
             "peptide_any_canonical", "riboseq_phase1_canonical"]
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def bare(x):
    return x.split(".")[0]


# --- gene id bridge and canonical transcripts from GENCODE v45 and v50 ------
sym2id, id2name, id2type, canon = defaultdict(set), {}, {}, {}
for rel in ("v45", "v50"):
    with gzip.open(f"{D}/gencode_{rel}/gencode.{rel}.annotation.gtf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] not in ("gene", "transcript"):
                continue
            att = p[8]
            gid = bare(re.search(r'gene_id "([^"]+)"', att).group(1))
            if p[2] == "gene":
                nm = re.search(r'gene_name "([^"]+)"', att).group(1)
                sym2id[nm.upper()].add(gid)
                id2name.setdefault(gid, nm)
                id2type.setdefault(gid, re.search(r'gene_type "([^"]+)"', att).group(1))
            elif rel == "v45" and 'tag "Ensembl_canonical"' in att:
                canon[gid] = bare(re.search(r'transcript_id "([^"]+)"', att).group(1))
log(f"bridge: {len(sym2id):,} symbols, {len(canon):,} canonical transcripts (v45)")


def to_ids(g):
    if g.upper().startswith("ENSG"):
        return {bare(g)}
    return sym2id.get(g.upper(), set())


# --- E5 per-transcript sORF background ---------------------------------------
e5_tx, e5_gene_tx = {}, defaultdict(list)
with gzip.open(f"{R}/sorf_random_orf_background.tsv.gz", "rt") as fh:
    cols = fh.readline().rstrip("\n").split("\t")
    for line in fh:
        r = dict(zip(cols, line.rstrip("\n").split("\t")))
        tid, gid = bare(r["transcript_id"]), bare(r["gene_id"])
        e5_tx[tid] = r
        e5_gene_tx[gid].append(tid)


def gene_tx(gid):
    """The canonical transcript's E5 row, else the longest transcript's."""
    t = canon.get(gid)
    if t in e5_tx:
        return e5_tx[t], True
    rows = [e5_tx[t] for t in e5_gene_tx.get(gid, [])]
    return (max(rows, key=lambda r: int(r["length"])), False) if rows else (None, False)


# --- TransCODE catalogues ----------------------------------------------------
p1_tier = {}
with open(f"{D}/riboseq_orfs/phase1/Ribo-seq_ORFs.all.bed") as fh:
    for line in fh:
        p = line.split("\t")
        p1_tier[p[3].split(":")[0]] = p[8]
p1_genes, p1_tx = {}, {}
with open(f"{D}/riboseq_orfs/data/Ribo-seq_ORFs.bed") as fh:
    for line in fh:
        p = line.rstrip("\n").split("\t")
        oid = p[3]
        # table.as columns: 17 geneName (ENSG), 22 all_transcript_ids, 23 all_gene_ids
        gids = {bare(x) for x in (p[17] + "," + p[23]).split(",") if x.startswith("ENSG")}
        p1_genes[oid] = gids
        p1_tx[oid] = {bare(x) for x in p[22].split(",") if x}
missing_tier = [o for o in p1_genes if o not in p1_tier]
log(f"phase 1: {len(p1_genes):,} ORFs with gene ids, {len(p1_tier):,} with tiers, "
    f"{len(missing_tier)} without a tier")
g_pep_any, g_pep_nonhla, g_ribo, g_pep_any_c, g_ribo_c = (set() for _ in range(5))
for oid, gids in p1_genes.items():
    tier = p1_tier.get(oid, "")
    for g in gids:
        g_ribo.add(g)
        if tier in PEP_ANY:
            g_pep_any.add(g)
        if tier in PEP_NONHLA:
            g_pep_nonhla.add(g)
        if canon.get(g) in p1_tx[oid]:
            g_ribo_c.add(g)
            if tier in PEP_ANY:
                g_pep_any_c.add(g)
n_p2, p2_unmapped = 0, set()
with open(f"{D}/riboseq_orfs/phase2/Ribo-seq_ORFs.comprehensive.bed") as fh:
    for line in fh:
        sym = line.split("\t")[3].split(":")[1]
        ids = to_ids(sym)
        n_p2 += 1
        if not ids:
            p2_unmapped.add(sym)
        g_ribo |= ids
log(f"phase 2: {n_p2:,} ORFs, {len(p2_unmapped)} gene symbols not in v45 or v50")


def evidence(gid):
    row, is_canon = gene_tx(gid)
    return {"peptide_any": gid in g_pep_any, "peptide_nonhla": gid in g_pep_nonhla,
            "riboseq_any": gid in g_ribo,
            "sorf_excess": bool(row) and float(row["any_p_ge"]) < 0.05,
            "peptide_any_canonical": gid in g_pep_any_c,
            "riboseq_phase1_canonical": gid in g_ribo_c,
            "_length": int(row["length"]) if row else None, "_canonical_used": is_canon,
            "_sorf": ({k: row[k] for k in ("any_obs", "any_null_mean", "any_p_ge",
                                           "aug_obs", "aug_null_mean", "aug_p_ge")}
                      if row else None)}


# --- matched null --------------------------------------------------------------
def quantile_bins(vals, q):
    s = sorted(v for v in vals.values() if v is not None)
    cuts = [s[int(len(s) * i / q)] for i in range(1, q)]
    return {k: (None if v is None else sum(v > c for c in cuts)) for k, v in vals.items()}


def run_set(name, cands, universe, expr, btype):
    """cands, universe: gene labels; expr: label -> expression; btype: label -> class."""
    genes = {}
    unmapped = []
    for g in universe:
        ids = to_ids(g)
        if not ids:
            unmapped.append(g)
            continue
        ev = [evidence(i) for i in sorted(ids)]
        merged = {k: any(e[k] for e in ev) for k in ENDPOINTS}
        merged["_length"] = next((e["_length"] for e in ev if e["_length"]), None)
        merged["_ids"] = sorted(ids)
        merged["_name"] = id2name.get(sorted(ids)[0], g)
        merged["_sorf"] = next((e["_sorf"] for e in ev if e["_sorf"]), None)
        genes[g] = merged
    cset = [g for g in cands if g in genes]
    pool = [g for g in genes if g not in set(cands)]
    eb = quantile_bins({g: expr.get(g) for g in genes}, 5)
    lb = quantile_bins({g: genes[g]["_length"] for g in genes}, 3)
    strata = defaultdict(lambda: defaultdict(list))
    for g in pool:
        strata[0][(eb[g], lb[g], btype.get(g))].append(g)
        strata[1][(eb[g], lb[g])].append(g)
        strata[2][(eb[g],)].append(g)
    match_pool, widen = {}, [0, 0, 0]
    for g in cset:
        keys = [(eb[g], lb[g], btype.get(g)), (eb[g], lb[g]), (eb[g],)]
        for lvl, k in enumerate(keys):
            if strata[lvl].get(k):
                match_pool[g] = strata[lvl][k]
                widen[lvl] += 1
                break
        else:
            match_pool[g] = pool
    obs = {k: sum(genes[g][k] for g in cset) / len(cset) for k in ENDPOINTS}
    rng = random.Random(SEED)
    null = {k: [] for k in ENDPOINTS}
    for _ in range(N_DRAWS):
        pick = [rng.choice(match_pool[g]) for g in cset]
        for k in ENDPOINTS:
            null[k].append(sum(genes[x][k] for x in pick) / len(pick))
    out = {}
    for k in ENDPOINTS:
        v = sorted(null[k])
        mu = statistics.fmean(v)
        ge = (1 + sum(x >= obs[k] for x in v)) / (1 + N_DRAWS)
        le = (1 + sum(x <= obs[k] for x in v)) / (1 + N_DRAWS)
        out[k] = {"observed": round(obs[k], 4), "n_observed": sum(genes[g][k] for g in cset),
                  "null_mean": round(mu, 4),
                  "null_central95": [round(v[int(0.025 * N_DRAWS)], 4),
                                     round(v[int(0.975 * N_DRAWS) - 1], 4)],
                  "ratio": round(obs[k] / mu, 3) if mu else None,
                  "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4),
                  "inside_central95": v[int(0.025 * N_DRAWS)] <= obs[k] <= v[int(0.975 * N_DRAWS) - 1]}
    log(f"{name}: {len(cset)} candidates (of {len(cands)}), pool {len(pool)}, "
        f"unmapped {len(unmapped)}, widened {widen}")
    for k in ENDPOINTS:
        o = out[k]
        log(f"   {k:<26} {o['observed']:.3f} vs null {o['null_mean']:.3f} "
            f"[{o['null_central95'][0]:.3f}, {o['null_central95'][1]:.3f}]  p={o['p_two_sided']}")
    return {"n_candidates_given": len(cands), "n_candidates_mapped": len(cset),
            "n_pool": len(pool), "unmapped": sorted(unmapped),
            "match_level_counts": {"expr+length+biotype": widen[0], "expr+length": widen[1],
                                   "expr only": widen[2]},
            "endpoints": out,
            "candidate_rows": {g: {k: genes[g][k] for k in ENDPOINTS + ["_ids", "_name", "_length", "_sorf"]}
                               for g in cset}}


def main():
    res = {"task": "E4 micropeptides: translation evidence for chord members against a matched null",
           "prereg": "results/sorf/PREREG.md", "n_draws": N_DRAWS, "seed": SEED,
           "catalogues": {"phase1_orfs": len(p1_genes), "phase2_comprehensive_orfs": n_p2,
                          "genes_peptide_any": len(g_pep_any), "genes_peptide_nonhla": len(g_pep_nonhla),
                          "genes_riboseq_any": len(g_ribo)},
           "sets": {}}
    e1 = json.load(open(f"{GC}/results/tahoe/tahoe_noncoding_members.json"))
    cu = [c["gene"] for c in e1["candidates"]]
    cexpr = {c["gene"]: c["mean_lognorm"] for c in e1["candidates"]}
    cbt = {c["gene"]: ("lncRNA" if c["biotype"] == "lncRNA" else "other") for c in e1["candidates"]}
    res["sets"]["cancer_primary_2of3"] = run_set("cancer 2 of 3", e1["primary_set_2of3"], cu, cexpr, cbt)
    res["sets"]["cancer_union"] = run_set("cancer union", e1["union_set"], cu, cexpr, cbt)

    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    vals = defaultdict(list)
    for c in e2["cohorts"].values():
        for r in c["lncrnas"]:
            vals[r["gene"]].append(r["mean_logcpm"])
    texpr = {g: statistics.fmean(v) for g, v in vals.items()}
    tbt = {g: "lncRNA" for g in e2["universe"]}
    res["sets"]["tcell_primary_2of3"] = run_set("T-cell 2 of 3", e2["primary_set_2of3"],
                                                e2["universe"], texpr, tbt)
    res["sets"]["tcell_union"] = run_set("T-cell union", e2["union_set"], e2["universe"], texpr, tbt)
    res["tcell_pairs_descriptive"] = {g: {k: v for k, v in evidence(i).items()}
                                      for g in e2["pairs_set"] for i in sorted(to_ids(g))}
    named = ["NEAT1", "MALAT1", "TALAM1", "LEF1-AS1", "NFYC-AS1"]
    res["named_genes"] = {g: {k: evidence(i)[k] for k in ENDPOINTS} | {"gene_id": i}
                          for g in named for i in sorted(to_ids(g))}
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(f"{R}/sorf_lookup.json", "w"), indent=1)
    log(f"wrote {R}/sorf_lookup.json")


if __name__ == "__main__":
    main()
