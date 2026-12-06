"""E13: are snoRNA host genes translated more often than matched non-coding genes?

Registered in results/sorf/PREREG.md ("E13", 8 November 2026) before any genome-wide count. Uses the E8 RiboCode and
ribotricer calls and the E8 salmon quantifications unchanged.

Hosts: the HGNC group (primary) and every pool-biotype gene whose span holds a same-strand snoRNA or scaRNA gene
(secondary). Pool: lncRNA and transcribed pseudogenes, minus both host sets. Null: each host matched on expression
ventile, length tercile and biotype class; widening drops biotype, then length, then takes the neighbouring
expression bins, then the whole pool. 10,000 draws, seed 20261108.

Run on gpucampus1 in the riboseq env, from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/riboseq_e8/e13_snohost_class.py
Out: results/sorf/sorf_e13_snohost_class.json
"""
import csv, json, math, random, re, statistics, sys
from collections import defaultdict

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords/bench/independent_validation/riboseq_e8")
import e8_tests as E  # parses GENCODE v45 on import; main() is not run
import e8_ribotricer as RT

OUT = f"{E.R}/sorf_e13_snohost_class.json"
SEED, N_DRAWS, N_EXPR = 20261108, 10_000, 20
POOL_TYPES = {"lncRNA": "lncRNA", "transcribed_processed_pseudogene": "tpseudo",
              "transcribed_unprocessed_pseudogene": "tpseudo", "transcribed_unitary_pseudogene": "tpseudo"}
CD8_QUERY = "/media/tansel/SSDExtea/e12/query/cd8_query.fa"


def gene_spans():
    spans = {}
    with open(f"{E.B}/ref/genes.gtf") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            gid = E.bare(re.search(r'gene_id "([^"]+)"', p[8]).group(1))
            spans[gid] = (p[0], int(p[3]), int(p[4]), p[6])
    return spans


def host_sets(spans):
    h = json.load(open(f"{E.R}/snorna_hosts_hgnc.json"))
    prim, dropped, unmapped = {}, [], []
    prev = {s.upper() for s in h["previous_symbols"]}
    for s in h["symbols"]:
        ids = E.sym2id.get(s.upper(), set())
        if not ids:
            unmapped.append(s)
            continue
        for i in ids:
            if E.id2type.get(i) == "protein_coding":
                dropped.append(f"{s}:{i}")
            else:
                prim[i] = s
    for s in prev:  # previous symbols that still name a current v45 gene (LRRC75A-AS1 is SNHG29)
        for i in E.sym2id.get(s, set()):
            if E.id2type.get(i) != "protein_coding" and i not in prim:
                prim[i] = E.id2name[i]
    sno = defaultdict(list)
    for g, (c, a, b, st) in spans.items():
        if E.id2type.get(g) in ("snoRNA", "scaRNA"):
            sno[(c, st)].append((a, b))
    sec = {}
    for g, (c, a, b, st) in spans.items():
        if E.id2type.get(g) not in POOL_TYPES:
            continue
        if any(a <= x and y <= b for x, y in sno.get((c, st), [])):
            sec[g] = E.id2name[g]
    return prim, sec, sorted(dropped), sorted(unmapped)


def bins(vals, q):
    s = sorted(vals.values())
    cuts = [s[int(len(s) * i / q)] for i in range(1, q)]
    return {k: sum(v > c for c in cuts) for k, v in vals.items()}


def run(name, hosts, pool, hit, expr):
    allg = list(hosts) + list(pool)
    eb = bins({g: expr.get(g, 0.0) for g in allg}, N_EXPR)
    lb = bins({g: E.length.get(g, 0) for g in allg}, 3)
    bt = {g: POOL_TYPES[E.id2type[g]] for g in allg}
    keys = [lambda g: (eb[g], lb[g], bt[g]), lambda g: (eb[g], lb[g]), lambda g: (eb[g],)]
    strata = [defaultdict(list) for _ in keys]
    for g in pool:
        for s, k in zip(strata, keys):
            s[k(g)].append(g)
    match, widen = {}, [0, 0, 0, 0, 0]
    for g in hosts:
        for lvl, (s, k) in enumerate(zip(strata, keys)):
            if s.get(k(g)):
                match[g] = s[k(g)]
                widen[lvl] += 1
                break
        else:
            near = [x for d in (-1, 1) for x in strata[2].get((eb[g] + d,), [])]
            match[g] = near or list(pool)
            widen[3 if near else 4] += 1
    obs_n = sum(hit(g) for g in hosts)
    obs = obs_n / len(hosts)
    rng = random.Random(SEED)
    hl = list(hosts)
    null = sorted(sum(hit(rng.choice(match[g])) for g in hl) / len(hl) for _ in range(N_DRAWS))
    mu = statistics.fmean(null)
    ge = (1 + sum(x >= obs for x in null)) / (1 + N_DRAWS)
    le = (1 + sum(x <= obs for x in null)) / (1 + N_DRAWS)
    lo, hi = null[int(0.025 * N_DRAWS)], null[int(0.975 * N_DRAWS) - 1]
    out = {"n_hosts": len(hl), "n_pool": len(pool), "n_observed": obs_n, "observed": round(obs, 4),
           "pool_rate": round(sum(hit(g) for g in pool) / len(pool), 4),
           "null_mean": round(mu, 4), "null_central95": [round(lo, 4), round(hi, 4)],
           "ratio": round(obs / mu, 3) if mu else None, "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4),
           "position": "above" if obs > hi else ("below" if obs < lo else "inside"),
           "match_level_counts": dict(zip(["expr+length+biotype", "expr+length", "expr", "neighbouring expr bins",
                                           "whole pool"], widen))}
    E.log(f"   {name}: {obs_n}/{len(hl)} = {obs:.3f} vs null {mu:.3f} [{lo:.3f}, {hi:.3f}] p={out['p_two_sided']} "
          f"pool {out['pool_rate']:.3f} widened {widen}")
    return out


def orf_detail(path, caller):
    """gene id -> list of called ORF lengths in codons."""
    d = defaultdict(list)
    csv.field_size_limit(10**9)
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if caller == "ribocode":
                pcol = "adjusted_pval" if "adjusted_pval" in r else "pval_combined"
                if float(r[pcol]) >= E.MAX_P:
                    continue
                n = int(r["ORF_length"]) // 3 if "ORF_length" in r else len(r.get("AAseq", "")) + 1
            else:
                if r["status"] != "translating" or int(r["length"]) < RT.MIN_NT:
                    continue
                n = int(r["length"]) // 3
            d[E.bare(r["gene_id"])].append(n)
    return d


def main():
    spans = gene_spans()
    prim, sec, dropped, unmapped = host_sets(spans)
    allhost = set(prim) | set(sec)
    pool = [g for g, t in E.id2type.items() if t in POOL_TYPES and g not in allhost and g in E.length]
    prim_ok = [g for g in prim if E.id2type.get(g) in POOL_TYPES and g in E.length]
    sec_ok = [g for g in sec if g in E.length]
    res = {"task": "E13: snoRNA host genes as a translated class against matched non-coding genes",
           "prereg": "results/sorf/PREREG.md, E13", "seed": SEED, "n_draws": N_DRAWS,
           "primary_hosts": {g: prim[g] for g in sorted(prim_ok, key=lambda x: prim[x])},
           "primary_dropped_protein_coding": dropped, "primary_unmapped": unmapped,
           "primary_other_biotype": sorted(f"{prim[g]}:{E.id2type.get(g)}" for g in prim if g not in prim_ok),
           "secondary_hosts_n": len(sec_ok), "overlap_primary_secondary": len(set(prim_ok) & set(sec_ok)),
           "pool_n": len(pool), "cohorts": {}}
    E.log(f"hosts: primary {len(prim_ok)}, secondary {len(sec_ok)}, overlap {res['overlap_primary_secondary']}; "
          f"pool {len(pool)}")
    for c in ("cd8", "sw480"):
        cfg = E.COHORTS[c]
        E.log(f"cohort {c}")
        rc = E.ribocode_calls(cfg["ribocode"])
        tc = RT.tricer_calls(f"{RT.T}/{c}_translating_ORFs.tsv")
        expr, n_lib = E.expression(cfg["rna"])
        hit_rc = lambda g: E.translated(g, rc)
        hit_tc = lambda g: RT.translated(g, tc)
        out = {"n_rna_libraries": n_lib,
               "primary_ribocode": run(f"{c} primary RiboCode", prim_ok, pool, hit_rc, expr),
               "secondary_ribotricer": run(f"{c} primary ribotricer", prim_ok, pool, hit_tc, expr),
               "secondary_annotation_set_ribocode": run(f"{c} annotation set RiboCode", sec_ok, pool, hit_rc, expr),
               "secondary_annotation_set_ribotricer": run(f"{c} annotation set ribotricer", sec_ok, pool, hit_tc,
                                                          expr)}
        rcl = orf_detail(cfg["ribocode"], "ribocode")
        tcl = orf_detail(f"{RT.T}/{c}_translating_ORFs.tsv", "ribotricer")
        out["per_primary_host"] = {prim[g]: {"gene_id": g, "tpm": round(math.expm1(expr.get(g, 0.0)), 2),
                                             "ribocode": hit_rc(g), "ribotricer": hit_tc(g),
                                             "ribocode_orfs": len(rcl.get(g, [])),
                                             "ribocode_codons": [min(rcl[g]), max(rcl[g])] if rcl.get(g) else None,
                                             "ribotricer_orfs": len(tcl.get(g, [])),
                                             "ribotricer_codons": [min(tcl[g]), max(tcl[g])] if tcl.get(g) else None}
                                   for g in sorted(prim_ok, key=lambda x: prim[x])}
        res["cohorts"][c] = out
        json.dump(res, open(OUT, "w"), indent=1)
    # descriptive: E12b CD8 PepQuery, hosts against other queried lncRNAs (already read)
    pq = json.load(open(f"{E.R}/sorf_e12b_pepquery.json"))["cohorts"]["cd8"]
    queried = set()
    for line in open(CD8_QUERY):
        if line.startswith(">"):
            f = line[1:].split("|")
            if f[2] in ("chord", "universe"):
                queried.add(f[3])
    hitg = set(pq["genes_hit"]["chord"]) | set(pq["genes_hit"]["universe"])
    hn = {prim[g].upper() for g in prim} | {E.id2name[g].upper() for g in sec} | \
         {s.upper() for s in json.load(open(f"{E.R}/snorna_hosts_hgnc.json"))["previous_symbols"]}
    hq = sorted(g for g in queried if g.upper() in hn)
    oq = sorted(g for g in queried if g.upper() not in hn)
    res["descriptive_e12b_cd8_peptides"] = {
        "note": "already read before E13 was registered; descriptive only",
        "hosts_queried": hq, "hosts_with_peptide": sorted(set(hq) & hitg),
        "others_queried": len(oq), "others_with_peptide": sorted(set(oq) & hitg)}
    json.dump(res, open(OUT, "w"), indent=1)
    E.log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
