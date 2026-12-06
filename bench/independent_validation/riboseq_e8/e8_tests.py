"""E8 of the micropeptides plan: are chord members translated more often than matched
non-members, judged by ribosome profiling from the cell types the chords came from?
(PREREG amendment 4, trimming 4a, MM.1S realignment 4b.)

Evidence per gene comes from RiboCode, run on the pooled libraries of one cohort
(e8_stage3.sh): ATG starts, at least 10 codons, adjusted p < 0.05.
  translated   any called ORF on any transcript of the gene; for protein-coding genes
               the annotated CDS does not count (RiboCode ORF_type "annotated").
  upstream     a called uORF or Overlap_uORF (protein-coding genes; secondary).
Expression is the mean over the cohort's RNA-seq libraries of log1p(gene TPM), from
salmon on GENCODE v45; length is the v45 Ensembl canonical transcript.

Main tests, with the E4 matched null unchanged (expression quintile, length tercile,
biotype class, widening as in E4; 10,000 draws; seed 20261021):
  cancer   E1 primary non-coding members against the E1 universe, in SW480 shCTRL
  tcell    E2 primary lncRNAs against the E2 universe, in CD8 T-cells; retired symbols
           bridged and reclassified ones dropped as in E4b (sorf_lookup_hgnc.json)
Secondary: upstream ORFs of the E10a coding members (cancer k60) in SW480; translation
efficiency of exhaustion genes, chronic against acute, per donor, in CD8.
Descriptive: footprints on the humanin and MOTS-c ORFs, located here by translating chrM
in the standard code (both are read in the cytosol; MOTS-c has AGG, a mitochondrial stop,
at codon 2), and the named genes.

Run on gpucampus1 in the riboseq env, from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/riboseq_e8/e8_tests.py sw480 [cd8 mm1s]
Out: results/sorf/sorf_e8_riboseq.json (cohorts already in the file are kept).
"""
import csv, glob, gzip, json, math, os, random, re, statistics, subprocess, sys, time
from collections import defaultdict

GC = "/media/tansel/PHEAVEN2/GeneChords"
B = "/media/tansel/SSDExtea/riboseq"
R = f"{GC}/results/sorf"
OUT = f"{R}/sorf_e8_riboseq.json"
N_DRAWS, SEED, MAX_P = 10_000, 20261021, 0.05
UPSTREAM = {"uORF", "Overlap_uORF"}
COHORTS = {
    "sw480": {"ribocode": f"{B}/ribocode/sw480/ribocode_sw480.txt", "rna": f"{B}/salmon/sw480",
              "ribo": f"{B}/aligned/sw480"},
    "cd8": {"ribocode": f"{B}/ribocode/cd8_ribo_f50/ribocode_cd8_ribo_f50.txt", "rna": f"{B}/salmon/cd8_rna",
            "ribo": f"{B}/aligned/cd8_ribo"},
    "mm1s": {"ribocode": f"{B}/ribocode/mm1s_local/ribocode_mm1s_local.txt", "rna": f"{B}/salmon/mm1s",
             "ribo": f"{B}/aligned/mm1s_local"},
}
EXHAUSTION = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX", "ENTPD1", "LAYN"]
NAMED = ["MALAT1", "NEAT1", "TALAM1", "SNHG12", "LEF1-AS1", "NFYC-AS1", "MT-RNR1", "MT-RNR2"]
PEPTIDES = {"humanin": ("MAPRGFSCLLLLTSEIDLPVKRRA", "standard"),
            "MOTS-c": ("MRWQEMGYIFYPRKLR", "standard")}
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
def bare(x): return x.split(".")[0]


# --- GENCODE v45: symbols, types, transcript to gene, canonical length ---------
sym2id, id2name, id2type, tx2gene, canon, exlen = defaultdict(set), {}, {}, {}, {}, defaultdict(int)
with open(f"{B}/ref/genes.gtf") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        p = line.split("\t", 9)
        if p[2] not in ("gene", "transcript", "exon"):
            continue
        att = p[8]
        gid = bare(re.search(r'gene_id "([^"]+)"', att).group(1))
        if p[2] == "gene":
            nm = re.search(r'gene_name "([^"]+)"', att).group(1)
            sym2id[nm.upper()].add(gid)
            id2name[gid] = nm
            id2type[gid] = re.search(r'gene_type "([^"]+)"', att).group(1)
            continue
        tid = bare(re.search(r'transcript_id "([^"]+)"', att).group(1))
        if p[2] == "transcript":
            tx2gene[tid] = gid
            if 'tag "Ensembl_canonical"' in att:
                canon[gid] = tid
        else:
            exlen[tid] += int(p[4]) - int(p[3]) + 1
length = {g: exlen[t] for g, t in canon.items()}
log(f"v45: {len(id2name):,} genes, {len(canon):,} canonical transcripts")

# E4b bridge: retired symbols kept only if HGNC still lists them as lncRNA
hg = json.load(open(f"{R}/sorf_lookup_hgnc.json"))
BRIDGED = {s: set(v[2]) for s, v in hg["hgnc_bridged_tcell"].items()}
RECLASSIFIED = set(hg["hgnc_reclassified_tcell"])


# E4's own symbol map for the cancer universes (GENCODE v45 and v50 names, built on gpubox1)
E4MAP = {s: set(v) for s, v in json.load(open(f"{R}/e8_symbol_ids.json"))["map"].items()}


def to_ids(g):
    ids = E4MAP.get(g) or sym2id.get(g.upper(), set())
    return ids or BRIDGED.get(g, set())


# --- per-cohort evidence and expression ----------------------------------------
def ribocode_calls(path):
    """gene id -> set of called ORF types (adjusted p < MAX_P)."""
    calls = defaultdict(set)
    with open(path) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        pcol = next(c for c in rd.fieldnames if c.lower() in ("adjusted_pval", "pval_combined"))
        n = 0
        for r in rd:
            if float(r[pcol]) >= MAX_P:
                continue
            calls[bare(r["gene_id"])].add(r["ORF_type"])
            n += 1
    log(f"   RiboCode: {n:,} ORFs at {pcol} < {MAX_P} on {len(calls):,} genes ({path})")
    return calls


def translated(gid, calls):
    types = calls.get(gid, set())
    if id2type.get(gid) == "protein_coding":
        return bool(types - {"annotated"})
    return bool(types)


def expression(rna_dir):
    """gene id -> mean over libraries of log1p(TPM summed over transcripts)."""
    libs = sorted(glob.glob(f"{rna_dir}/*/quant.sf"))
    acc = defaultdict(list)
    for f in libs:
        tpm = defaultdict(float)
        with open(f) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                g = tx2gene.get(bare(r["Name"].split("|")[0]))
                if g:
                    tpm[g] += float(r["TPM"])
        for g, v in tpm.items():
            acc[g].append(math.log1p(v))
    log(f"   RNA-seq: {len(libs)} libraries ({rna_dir})")
    return {g: statistics.fmean(v) for g, v in acc.items()}, len(libs)


# --- matched null, as in E4 (sorf_lookup.run_set) ------------------------------
def quantile_bins(vals, q):
    s = sorted(v for v in vals.values() if v is not None)
    if not s:
        return {k: None for k in vals}
    cuts = [s[int(len(s) * i / q)] for i in range(1, q)]
    return {k: (None if v is None else sum(v > c for c in cuts)) for k, v in vals.items()}


def run_set(name, cands, universe, btype, endpoint, gexpr):
    """endpoint: gene id -> bool. Genes with several ids count if any id is positive."""
    genes, unmapped = {}, []
    for g in universe:
        ids = sorted(to_ids(g))
        if not ids:
            unmapped.append(g)
            continue
        genes[g] = {"hit": any(endpoint(i) for i in ids), "ids": ids,
                    "expr": max((gexpr.get(i, 0.0) for i in ids)),
                    "len": next((length[i] for i in ids if i in length), None)}
    cset = [g for g in cands if g in genes]
    pool = [g for g in genes if g not in set(cands)]
    eb = quantile_bins({g: genes[g]["expr"] for g in genes}, 5)
    lb = quantile_bins({g: genes[g]["len"] for g in genes}, 3)
    strata = defaultdict(lambda: defaultdict(list))
    for g in pool:
        strata[0][(eb[g], lb[g], btype.get(g))].append(g)
        strata[1][(eb[g], lb[g])].append(g)
        strata[2][(eb[g],)].append(g)
    match_pool, widen = {}, [0, 0, 0]
    for g in cset:
        for lvl, k in enumerate([(eb[g], lb[g], btype.get(g)), (eb[g], lb[g]), (eb[g],)]):
            if strata[lvl].get(k):
                match_pool[g] = strata[lvl][k]
                widen[lvl] += 1
                break
        else:
            match_pool[g] = pool
    obs = sum(genes[g]["hit"] for g in cset) / len(cset)
    rng = random.Random(SEED)
    null = sorted(sum(genes[rng.choice(match_pool[g])]["hit"] for g in cset) / len(cset)
                  for _ in range(N_DRAWS))
    mu = statistics.fmean(null)
    ge = (1 + sum(x >= obs for x in null)) / (1 + N_DRAWS)
    le = (1 + sum(x <= obs for x in null)) / (1 + N_DRAWS)
    lo, hi = null[int(0.025 * N_DRAWS)], null[int(0.975 * N_DRAWS) - 1]
    out = {"n_candidates_given": len(cands), "n_candidates_mapped": len(cset), "n_pool": len(pool),
           "unmapped": sorted(unmapped),
           "match_level_counts": {"expr+length+biotype": widen[0], "expr+length": widen[1], "expr only": widen[2]},
           "observed": round(obs, 4), "n_observed": sum(genes[g]["hit"] for g in cset),
           "pool_rate": round(sum(genes[g]["hit"] for g in pool) / max(1, len(pool)), 4),
           "null_mean": round(mu, 4), "null_central95": [round(lo, 4), round(hi, 4)],
           "ratio": round(obs / mu, 3) if mu else None, "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4),
           "inside_central95": lo <= obs <= hi,
           "candidates_hit": sorted(g for g in cset if genes[g]["hit"])}
    log(f"   {name}: {out['n_observed']}/{len(cset)} = {obs:.3f} vs null {mu:.3f} [{lo:.3f}, {hi:.3f}] "
        f"p={out['p_two_sided']}; pool {out['pool_rate']:.3f}; unmapped {len(unmapped)}, widened {widen}")
    return out


# --- humanin and MOTS-c: locate on chrM and count footprints --------------------
STD = {a + b + c: aa for (a, b, c), aa in zip(
    ((x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"),
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
MITO = dict(STD, TGA="W", ATA="M", AGA="*", AGG="*")
COMP = str.maketrans("ACGT", "TGCA")


def chrM_seq():
    s = subprocess.run(["samtools", "faidx", f"{B}/ref/genome.fa", "chrM"], capture_output=True,
                       text=True, check=True).stdout
    return "".join(s.split("\n")[1:]).upper()


def locate(pep, code, seq):
    """1-based chrM interval and strand of the codons for pep, stop included."""
    table = STD if code == "standard" else MITO
    for strand, s in (("+", seq), ("-", seq.translate(COMP)[::-1])):
        for f in range(3):
            aa = "".join(table.get(s[i:i + 3], "X") for i in range(f, len(s) - 2, 3))
            k = aa.find(pep)
            if k >= 0:
                a = f + 3 * k
                b = a + 3 * (len(pep) + 1)
                if strand == "+":
                    return a + 1, b, strand
                return len(seq) - b + 1, len(seq) - a, strand
    return None


def footprints(ribo_dir, peps):
    out = {}
    for d in sorted(glob.glob(f"{ribo_dir}/*/done")):
        run = os.path.basename(os.path.dirname(d))
        bam = f"{os.path.dirname(d)}/genome.final.bam"
        total = int(subprocess.run(["samtools", "view", "-c", "-F", "260", bam], capture_output=True,
                                   text=True).stdout or 0)
        row = {"unique_reads": total}
        for name, loc in peps.items():
            if not loc:
                continue
            a, b, strand = loc
            flag = ["-F", "276"] if strand == "+" else ["-f", "16", "-F", "260"]
            n = int(subprocess.run(["samtools", "view", "-c", *flag, bam, f"chrM:{a}-{b}"],
                                   capture_output=True, text=True).stdout or 0)
            row[name] = {"reads": n, "per_million": round(1e6 * n / total, 3) if total else None}
        out[run] = row
    return out


# --- translation efficiency, chronic against acute, per donor (CD8) -------------
def cd8_te(genes):
    runs = {}
    with open(f"{B}/runs.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m = re.search(r"(acute|chronic|re-activated), donor (\d+)", r["title"])
            if m and r["project"] in ("cd8_ribo", "cd8_rna"):
                runs[(r["project"], m.group(1), m.group(2))] = r["run"]
    ids = {g: sorted(i for i in to_ids(g) if id2type.get(i) == "protein_coding") for g in genes}
    bams = {k: f"{B}/aligned/cd8_ribo/{v}/genome.final.bam" for k, v in runs.items() if k[0] == "cd8_ribo"}
    fc = f"{B}/ribocode/cd8_ribo/cds_counts.txt"
    if not os.path.exists(fc):
        subprocess.run(["featureCounts", "-T", "4", "-s", "1", "-t", "CDS", "-g", "gene_id", "-a",
                        f"{B}/ref/genes.gtf", "-o", fc, *bams.values()], check=True, capture_output=True)
    cnt, lib_tot = defaultdict(dict), {}
    with open(fc) as fh:
        rows = [l.rstrip("\n").split("\t") for l in fh if not l.startswith("#")]
    head = rows[0]
    for j, b in enumerate(head[6:], 6):
        lib_tot[b] = sum(int(r[j]) for r in rows[1:])
        for r in rows[1:]:
            cnt[b][bare(r[0])] = int(r[j])
    out = {}
    for g, gi in ids.items():
        per = {}
        for (proj, state, donor), run in runs.items():
            if proj != "cd8_ribo":
                continue
            b = bams[(proj, state, donor)]
            rna = runs.get(("cd8_rna", state, donor))
            if not rna or not gi:
                continue
            q = f"{B}/salmon/cd8_rna/{rna}/quant.sf"
            tpm = 0.0
            with open(q) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    if tx2gene.get(bare(r["Name"].split("|")[0])) in gi:
                        tpm += float(r["TPM"])
            cpm = 1e6 * sum(cnt[b].get(i, 0) for i in gi) / max(1, lib_tot[b])
            per.setdefault(donor, {})[state] = round(math.log2((cpm + 1) / (tpm + 1)), 3)
        diffs = {d: round(v["chronic"] - v["acute"], 3) for d, v in per.items() if {"chronic", "acute"} <= set(v)}
        out[g] = {"log2_te_by_donor": per, "chronic_minus_acute": diffs,
                  "n_donors_up": sum(x > 0 for x in diffs.values()), "n_donors": len(diffs)}
        log(f"   TE {g}: chronic minus acute by donor {diffs}")
    return out


def main():
    want = sys.argv[1:] or ["sw480"]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.update({"task": "E8 micropeptides: translation in matched cell types (RiboCode) against a matched null",
                "prereg": "results/sorf/PREREG.md, amendments 4, 4a, 4b, 4c", "n_draws": N_DRAWS, "seed": SEED,
                "orf_call_rule": f"RiboCode, ATG, >= 10 codons, adjusted p < {MAX_P}; protein-coding CDS excluded"})
    res.setdefault("cohorts", {})
    seq = chrM_seq()
    peps = {k: locate(p, code, seq) for k, (p, code) in PEPTIDES.items()}
    res["chrM_orfs"] = {k: (dict(zip(("start", "end", "strand"), v)) if v else None) for k, v in peps.items()}
    log(f"chrM ORFs: {res['chrM_orfs']}")
    for c in want:
        cfg = COHORTS[c]
        log(f"cohort {c}")
        if not os.path.exists(cfg["ribocode"]):
            log("   no RiboCode calls: uninformative for ORF calling (amendment 4b), footprints only")
            res["cohorts"][c] = {"orf_calling": "uninformative, no read length passed metaplots (amendment 4b)",
                                 "chrM_footprints": footprints(cfg["ribo"], peps)}
            json.dump(res, open(OUT, "w"), indent=1)
            log(f"wrote {OUT} ({c})")
            continue
        calls = ribocode_calls(cfg["ribocode"])
        gexpr, n_rna = expression(cfg["rna"])
        tr = lambda i: translated(i, calls)
        up = lambda i: id2type.get(i) == "protein_coding" and bool(calls.get(i, set()) & UPSTREAM)
        out = {"n_rna_libraries": n_rna, "n_genes_with_calls": len(calls),
               "orf_types": dict(sorted(((t, sum(t in v for v in calls.values()))
                                         for t in {t for v in calls.values() for t in v}))),
               "tests": {}, "secondary": {}}
        if c == "sw480":
            e1 = json.load(open(f"{GC}/results/tahoe_noncoding_members.json"))
            cu = [x["gene"] for x in e1["candidates"]]
            cbt = {x["gene"]: ("lncRNA" if x["biotype"] == "lncRNA" else "other") for x in e1["candidates"]}
            out["tests"]["cancer_primary_2of3"] = run_set("cancer non-coding, 2 of 3", e1["primary_set_2of3"],
                                                          cu, cbt, tr, gexpr)
            e10a = json.load(open(f"{GC}/results/tahoe_coding_members.json"))
            ku = [x["gene"] for x in e10a["candidates"]]
            out["secondary"]["cancer_coding_k60_upstream"] = run_set(
                "cancer coding k60, upstream ORF", e10a["primary_k60_2of3"], ku, {}, up, gexpr)
        if c == "cd8":
            e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
            uni = [g for g in e2["universe"] if g not in RECLASSIFIED]
            out["dropped_reclassified"] = sorted(set(e2["universe"]) - set(uni))
            out["tests"]["tcell_primary_2of3"] = run_set("T-cell lncRNA, 2 of 3", e2["primary_set_2of3"],
                                                         uni, {g: "lncRNA" for g in uni}, tr, gexpr)
            out["secondary"]["exhaustion_te"] = cd8_te(EXHAUSTION)
        out["named_genes"] = {g: {i: {"type": id2type.get(i), "orf_types": sorted(calls.get(i, set())),
                                      "translated": translated(i, calls),
                                      "log1p_tpm": round(gexpr.get(i, 0.0), 3)} for i in sorted(to_ids(g))}
                              for g in NAMED}
        out["chrM_footprints"] = footprints(cfg["ribo"], peps)
        res["cohorts"][c] = out
        json.dump(res, open(OUT, "w"), indent=1)
        log(f"wrote {OUT} ({c})")


if __name__ == "__main__":
    main()
