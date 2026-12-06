"""E10 of the micropeptides plan: do protein-coding chord members carry more
translated ORFs in their UTRs than matched coding genes that no chord selected?

E4 tested only the non-coding members. Most small ORFs with translation evidence
sit in the UTRs of mRNAs: upstream ORFs (uORF, and uoORF overlapping the start
codon) and downstream ORFs (dORF, and doORF overlapping the stop codon). This
asks the E4 question of the protein-coding members.

Inputs (all on gpubox1 under ~/Dev/GeneChords):
  results/tahoe/tahoe_coding_members.json       E10a, cancer coding chord and universe
  results/attribution_de/cd4_memory_vs_rest.json, cd4_memory_vs_rest_all_genes.csv
                                                T-cell CD4+ memory chord and universe
  data/sorf/gencode_v45 pc_transcripts FASTA     canonical UTR lengths and 5'UTR sequence
  data/sorf/gencode_v45 annotation GTF           which genes lie on chrM
  data/sorf/riboseq_orfs                          TransCODE Phase 1 and Phase 2
The symbol bridge, canonical transcripts and Phase 1 tiers come from
sorf_lookup.py, imported unchanged.

Endpoints per gene (fixed in results/sorf/PREREG.md amendment 2 before this ran):
  up_riboseq     a Phase 1 or Phase 2 ORF the catalogue labels uORF or uoORF. PRIMARY.
  up_peptide     a Phase 1 uORF or uoORF with any peptide support tier.
  down_riboseq   a Phase 1 or Phase 2 ORF the catalogue labels dORF or doORF.
  utr_peptide    a Phase 1 ORF of any of the four UTR types with any peptide tier.
  uatg           the canonical 5'UTR contains an ATG (sequence only, no catalogue).

Universe: protein-coding genes (GENCODE v45) with an Ensembl canonical transcript
in the FASTA, outside chrM (no UTRs, and TransCODE has no chrM). Matched null: for
each candidate, a non-candidate in the same stratum of expression (quintile),
canonical 5'UTR length (tercile) and 3'UTR length (tercile); an empty stratum
widens by dropping the 3'UTR, then the 5'UTR. 10,000 draws.

Standard library only. Run: python3 sorf_utr_lookup.py
"""
import csv, gzip, json, os, random, re, statistics, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sorf_lookup as e4  # noqa: E402

GC, D, R = e4.GC, e4.D, e4.R
N_DRAWS, SEED = e4.N_DRAWS, e4.SEED
ENDPOINTS = ["up_riboseq", "up_peptide", "down_riboseq", "utr_peptide", "uatg"]
UP, DOWN = {"uORF", "uoORF"}, {"dORF", "doORF"}
log = e4.log

# --- canonical transcripts: UTR lengths and 5'UTR sequence (FASTA headers) ---
canon_tx = {t: g for g, t in e4.canon.items()}
tx = {}
with gzip.open(f"{D}/gencode_v45/gencode.v45.pc_transcripts.fa.gz", "rt") as fh:
    cur, seq = None, []

    def flush():
        if cur:
            h, s = cur, "".join(seq)
            u5 = re.search(r"\|UTR5:(\d+)-(\d+)\|", h)
            u3 = re.search(r"\|UTR3:(\d+)-(\d+)\|", h)
            cds = re.search(r"\|CDS:(\d+)-(\d+)\|", h)
            if cds:
                tx[h.split("|")[0][1:].split(".")[0]] = {
                    "utr5": int(u5.group(2)) - int(u5.group(1)) + 1 if u5 else 0,
                    "utr3": int(u3.group(2)) - int(u3.group(1)) + 1 if u3 else 0,
                    "uatg": bool(u5) and "ATG" in s[int(u5.group(1)) - 1:int(u5.group(2))].upper()}
    for line in fh:
        if line.startswith(">"):
            flush()
            t = line[1:].split("|")[0].split(".")[0]
            cur, seq = (line.strip(), []) if t in canon_tx else (None, [])
        elif cur:
            seq.append(line.strip())
    flush()
log(f"canonical coding transcripts with a CDS in the FASTA: {len(tx):,}")

# --- chromosome of each gene (GTF), to set chrM aside ------------------------
gene_chrom = {}
with gzip.open(f"{D}/gencode_v45/gencode.v45.annotation.gtf.gz", "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        p = line.split("\t", 9)
        if p[2] == "gene":
            gene_chrom[e4.bare(re.search(r'gene_id "([^"]+)"', p[8]).group(1))] = p[0]

# --- UTR ORFs per gene ---------------------------------------------------------
g_up, g_down, g_up_pep, g_utr_pep = (set() for _ in range(4))
p1_types = defaultdict(int)
with open(f"{D}/riboseq_orfs/data/Ribo-seq_ORFs.bed") as fh:
    for line in fh:
        p = line.rstrip("\n").split("\t")
        oid, typ = p[3], p[16]
        p1_types[typ] += 1
        tier = e4.p1_tier.get(oid, "")
        for g in e4.p1_genes.get(oid, ()):
            if typ in UP:
                g_up.add(g)
                if tier in e4.PEP_ANY:
                    g_up_pep.add(g)
            if typ in DOWN:
                g_down.add(g)
            if typ in UP | DOWN and tier in e4.PEP_ANY:
                g_utr_pep.add(g)
p2_pos = defaultdict(int)
with open(f"{D}/riboseq_orfs/phase2/Ribo-seq_ORFs.comprehensive.bed") as fh:
    for line in fh:
        # name is orf_id:gene:orf_type (uORF, uoORF, dORF, doORF, intORF, lncRNA, PT, CDS)
        _, sym, typ = line.split("\t")[3].split(":")[:3]
        p2_pos[typ] += 1
        for g in e4.to_ids(sym):
            if typ in UP:
                g_up.add(g)
            if typ in DOWN:
                g_down.add(g)
log(f"phase 1 ORF types {dict(p1_types)}; phase 2 ORF types {dict(p2_pos)}")


def evidence(gid):
    t = tx.get(e4.canon.get(gid))
    return {"up_riboseq": gid in g_up, "up_peptide": gid in g_up_pep,
            "down_riboseq": gid in g_down, "utr_peptide": gid in g_utr_pep,
            "uatg": bool(t) and t["uatg"],
            "_utr5": t["utr5"] if t else None, "_utr3": t["utr3"] if t else None}


def run_set(name, cands, universe, expr):
    genes, dropped = {}, defaultdict(list)
    for g in universe:
        ids = sorted(i for i in e4.to_ids(g) if e4.id2type.get(i) == "protein_coding")
        if not ids:
            dropped["not mapped to a protein-coding gene"].append(g)
            continue
        if all(gene_chrom.get(i) == "chrM" for i in ids):
            dropped["chrM"].append(g)
            continue
        ev = [evidence(i) for i in ids]
        ev = [x for x in ev if x["_utr5"] is not None]
        if not ev:
            dropped["no canonical transcript with a CDS"].append(g)
            continue
        m = {k: any(x[k] for x in ev) for k in ENDPOINTS}
        m["_utr5"], m["_utr3"], m["_ids"] = ev[0]["_utr5"], ev[0]["_utr3"], ids
        genes[g] = m
    cs = set(cands)
    cset = [g for g in cands if g in genes]
    pool = [g for g in genes if g not in cs]
    if not genes:
        raise SystemExit(f"{name}: no universe gene survived; dropped {({k: len(v) for k, v in dropped.items()})}")
    eb = e4.quantile_bins({g: expr.get(g) for g in genes}, 5)
    b5 = e4.quantile_bins({g: genes[g]["_utr5"] for g in genes}, 3)
    b3 = e4.quantile_bins({g: genes[g]["_utr3"] for g in genes}, 3)
    strata = [defaultdict(list) for _ in range(3)]
    keys = lambda g: [(eb[g], b5[g], b3[g]), (eb[g], b5[g]), (eb[g],)]
    for g in pool:
        for lvl, k in enumerate(keys(g)):
            strata[lvl][k].append(g)
    match_pool, widen = {}, [0, 0, 0, 0]
    for g in cset:
        for lvl, k in enumerate(keys(g)):
            if strata[lvl].get(k):
                match_pool[g] = strata[lvl][k]
                widen[lvl] += 1
                break
        else:
            match_pool[g] = pool
            widen[3] += 1
    obs = {k: sum(genes[g][k] for g in cset) / len(cset) for k in ENDPOINTS}
    rng = random.Random(SEED)
    null = {k: [] for k in ENDPOINTS}
    for _ in range(N_DRAWS):
        pick = [rng.choice(match_pool[g]) for g in cset]
        for k in ENDPOINTS:
            null[k].append(sum(genes[x][k] for x in pick) / len(pick))
    out = {}
    lo, hi = int(0.025 * N_DRAWS), int(0.975 * N_DRAWS) - 1
    for k in ENDPOINTS:
        v = sorted(null[k])
        mu = statistics.fmean(v)
        ge = (1 + sum(x >= obs[k] for x in v)) / (1 + N_DRAWS)
        le = (1 + sum(x <= obs[k] for x in v)) / (1 + N_DRAWS)
        out[k] = {"observed": round(obs[k], 4), "n_observed": sum(genes[g][k] for g in cset),
                  "null_mean": round(mu, 4), "null_central95": [round(v[lo], 4), round(v[hi], 4)],
                  "ratio": round(obs[k] / mu, 3) if mu else None,
                  "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4),
                  "inside_central95": v[lo] <= obs[k] <= v[hi]}
    log(f"{name}: {len(cset)} candidates (of {len(cands)}), pool {len(pool)}, "
        f"dropped {({k: len(v) for k, v in dropped.items()})}, widened {widen}")
    for k in ENDPOINTS:
        o = out[k]
        log(f"   {k:<14} {o['observed']:.3f} vs null {o['null_mean']:.3f} "
            f"[{o['null_central95'][0]:.3f}, {o['null_central95'][1]:.3f}]  p={o['p_two_sided']}")
    return {"n_candidates_given": len(cands), "n_candidates_used": len(cset), "n_pool": len(pool),
            "dropped": {k: sorted(v) if len(v) < 60 else len(v) for k, v in dropped.items()},
            "dropped_candidates": sorted(g for g in cands if g not in genes),
            "match_level_counts": {"expr+utr5+utr3": widen[0], "expr+utr5": widen[1],
                                   "expr only": widen[2], "whole pool": widen[3]},
            "endpoints": out,
            "candidate_rows": {g: {k: genes[g][k] for k in ENDPOINTS + ["_ids", "_utr5", "_utr3"]}
                               for g in cset}}


def main():
    res = {"task": "E10 micropeptides: UTR ORFs of protein-coding chord members against a matched null",
           "prereg": "results/sorf/PREREG.md, amendment 2", "n_draws": N_DRAWS, "seed": SEED,
           "phase1_orf_types": dict(p1_types), "phase2_orf_types": dict(p2_pos),
           "genes_up_riboseq": len(g_up), "genes_down_riboseq": len(g_down),
           "genes_up_peptide": len(g_up_pep), "genes_utr_peptide": len(g_utr_pep), "sets": {}}
    e10a = json.load(open(f"{GC}/results/tahoe/tahoe_coding_members.json"))
    cu = [c["gene"] for c in e10a["candidates"]]
    cexpr = {c["gene"]: c["mean_lognorm"] for c in e10a["candidates"]}
    res["sets"]["cancer_k60_2of3"] = run_set("cancer coding k60, 2 of 3", e10a["primary_k60_2of3"], cu, cexpr)
    res["sets"]["cancer_k180_2of3"] = run_set("cancer coding k180, 2 of 3",
                                              e10a["secondary_k180_2of3"], cu, cexpr)

    A = f"{GC}/results/attribution_de"
    top = [r["gene"] for r in json.load(open(f"{A}/cd4_memory_vs_rest.json"))["top_genes"]]
    texpr = {}
    with open(f"{A}/cd4_memory_vs_rest_all_genes.csv") as fh:
        for r in csv.DictReader(fh):
            m = (float(r["mean_memory"]) + float(r["mean_rest"])) / 2
            if m > 0:
                texpr[r["gene"]] = m
    res["sets"]["tcell_cd4mem_top60"] = run_set("T-cell CD4+ memory top 60", top, list(texpr), texpr)
    exh = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX", "ENTPD1", "LAYN"]
    named = sorted(set(exh) | {"HSPA8", "HSP90AA1", "RACK1", "TMSB10", "PTMA"})
    res["named_genes_descriptive"] = {g: {k: v for k, v in evidence(i).items()} | {"gene_id": i}
                                      for g in named for i in sorted(e4.to_ids(g))
                                      if e4.id2type.get(i) == "protein_coding"}
    res["seconds"] = round(time.time() - e4.t0)
    json.dump(res, open(f"{R}/sorf_utr_lookup.json", "w"), indent=1)
    log(f"wrote {R}/sorf_utr_lookup.json")


if __name__ == "__main__":
    main()
