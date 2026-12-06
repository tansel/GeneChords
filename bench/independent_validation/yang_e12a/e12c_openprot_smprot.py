"""E12c: OpenProt 2.2 and SmProt 2.0 MS evidence for the chord genes against the rest of their universe.

Registered in results/sorf/PREREG.md ("E12c") before either file was read.

OpenProt: a gene has MS evidence if one of its AltProts (isoforms excluded) has MS score >= 1 (sum of unique
peptides per study); the strict tier needs >= 2. OpenProt rows name a transcript (Ensembl or RefSeq) and a gene
symbol; Ensembl transcripts are mapped to genes through GENCODE v45, other rows through the E8 symbol map.
SmProt: MS annotation IDs are joined to the known-database and literature-mining annotations for a gene ID.

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/yang_e12a/e12c_openprot_smprot.py
Out: results/sorf/sorf_e12c_openprot_smprot.json
"""
import csv, gzip, json, sys
from collections import defaultdict

GC = "/media/tansel/PHEAVEN2/GeneChords"
R = f"{GC}/results/sorf"
DB = "/media/tansel/SSDExtea/e12/db"
TXFA = "/media/tansel/SSDExtea/riboseq/ref/gencode.v45.transcripts.fa.gz"
OUT = f"{R}/sorf_e12c_openprot_smprot.json"
sys.path.insert(0, f"{GC}/bench/independent_validation/riboseq_e8")
import e8_tests as E  # noqa: E402

bare = lambda x: x.split(".")[0]


def tx2gene():
    m = {}
    with gzip.open(TXFA, "rt") as f:
        for line in f:
            if line.startswith(">"):
                p = line[1:].split("|")
                m[bare(p[0])] = bare(p[1])
    return m


def openprot(t2g):
    best = defaultdict(int)  # gene id -> max MS score over its AltProts
    n_rows = n_alt = 0
    with open(f"{DB}/human-openprot-2_2-altprots+isoforms.tsv") as f:
        r = csv.reader(f, delimiter="\t")
        hdr = next(r)
        i_type, i_sym, i_tx, i_ms = (hdr.index(c) for c in
                                     ("protein type", "gene symbol", "transcript accession", "MS score"))
        for row in r:
            n_rows += 1
            if row[i_type] != "AltProt":
                continue
            n_alt += 1
            ms = int(float(row[i_ms] or 0))
            tx = bare(row[i_tx])
            gids = {t2g[tx]} if tx in t2g else {bare(i) for i in E.to_ids(row[i_sym])}
            for g in gids:
                best[g] = max(best[g], ms)
    return best, n_rows, n_alt


def smprot():
    ms_ids = set()
    with gzip.open(f"{DB}/SmProt2_human_MS.annotation.txt.gz", "rt") as f:
        for line in f:
            ms_ids.add(line.split("\t")[0])
    genes, mapped = defaultdict(set), set()
    for fn in ("SmProt2_human_KnownDatabase.annotation.txt.gz", "SmProt2_human_LiteratureMining.annotation.txt.gz"):
        with gzip.open(f"{DB}/{fn}", "rt") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            i_id, i_g = hdr.index("smPEPID"), hdr.index("GeneID")
            for line in f:
                p = line.rstrip("\n").split("\t")
                if p[i_id] in ms_ids and p[i_g].startswith("ENSG"):
                    genes[bare(p[i_g])].add(p[i_id])
                    mapped.add(p[i_id])
    return genes, len(ms_ids), len(mapped)


def sets():
    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    rec = set(json.load(open(f"{R}/sorf_e8_riboseq.json"))["cohorts"]["cd8"]["dropped_reclassified"])
    t_uni = [g for g in e2["universe"] if g not in rec]
    t_c = [g for g in e2["primary_set_2of3"] if g in t_uni]
    e1 = json.load(open(f"{E.GC}/results/tahoe_noncoding_members.json"))
    c_uni = [x["gene"] for x in e1["candidates"]]
    c_c = e1["primary_set_2of3"]
    return {"tcell": (t_c, t_uni), "cancer": (c_c, c_uni)}


def compare(cands, uni, has):
    ids = {g: {bare(i) for i in E.to_ids(g)} for g in uni}
    mapped = [g for g in uni if ids[g]]
    cs = set(cands)
    c_m = [g for g in mapped if g in cs]
    r_m = [g for g in mapped if g not in cs]
    hit = lambda g: any(has(i) for i in ids[g])
    a, c = sum(map(hit, c_m)), sum(map(hit, r_m))
    from scipy.stats import fisher_exact
    p = fisher_exact([[a, len(c_m) - a], [c, len(r_m) - c]])[1]
    return {"candidates_mapped": len(c_m), "candidates_hit": a, "rest_mapped": len(r_m), "rest_hit": c,
            "frac_candidates": round(a / len(c_m), 4), "frac_rest": round(c / len(r_m), 4),
            "fisher_p_two_sided": round(p, 4), "candidate_genes_hit": sorted(g for g in c_m if hit(g))}


def main():
    t2g = tx2gene()
    op, n_rows, n_alt = openprot(t2g)
    sp, n_ms, n_ms_mapped = smprot()
    tri = json.load(open(f"{R}/sorf_e8_ribotricer.json"))["cohorts"]["cd8"]["per_candidate"]
    cd8_called = sorted(g for g, v in tri.items() if v["ribocode"] or v["ribotricer"])
    hosts = sorted(g for g, v in tri.items() if v["snorna_host"])
    named = ["MALAT1", "NEAT1", "TALAM1", "LEF1-AS1", "NFYC-AS1", "MT-RNR1", "MT-RNR2", "ENTPD1-AS1"]
    endpoints = {"openprot_ms1": lambda g: op.get(g, 0) >= 1, "openprot_ms2": lambda g: op.get(g, 0) >= 2,
                 "smprot_ms": lambda g: g in sp}
    res = {"task": "E12c: OpenProt 2.2 and SmProt 2.0 MS evidence, chord genes against their universe",
           "prereg": "results/sorf/PREREG.md, E12c",
           "openprot": {"file": "human-openprot-2_2-altprots+isoforms.tsv (release 2025-02-06)", "rows": n_rows,
                        "altprot_rows": n_alt, "genes_any_altprot": len(op),
                        "genes_ms1": sum(v >= 1 for v in op.values()), "genes_ms2": sum(v >= 2 for v in op.values())},
           "smprot": {"ms_ids": n_ms, "ms_ids_with_gene": n_ms_mapped, "genes": len(sp)},
           "sets": {}, "per_gene": {}}
    for name, (c, u) in sets().items():
        res["sets"][name] = {ep: compare(c, u, f) for ep, f in endpoints.items()}
    for g in sorted(set(cd8_called) | set(hosts) | set(named)):
        ids = {bare(i) for i in E.to_ids(g)}
        res["per_gene"][g] = {"openprot_max_ms": max([op.get(i, 0) for i in ids], default=0),
                              "smprot_ms_ids": sorted({x for i in ids for x in sp.get(i, ())}),
                              "cd8_called": g in cd8_called, "snorna_host": g in hosts}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
