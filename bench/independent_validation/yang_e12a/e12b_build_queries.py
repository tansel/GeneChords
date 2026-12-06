"""E12b step 1: build the PepQuery query FASTA files, as registered in results/sorf/PREREG.md ("E12b").

Query ORFs: every ORF called by RiboCode (AAseq column, call rule as in E8) or Ribotricer (translating, at least
30 nt, translated from its genomic blocks on GRCh38) on a gene in the E8 universe of the cohort. The annotated
CDS of a protein-coding gene is left out, as in E8. Positive control: every TransCODE Phase 1 ORF with non-HLA
peptide support (peptidein_nonhla, nonhla_only).

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/yang_e12a/e12b_build_queries.py
Out: /media/tansel/SSDExtea/e12/query/{cd8,sw480}_query.fa and results/sorf/sorf_e12b_queries.json
"""
import csv, json, os, re, sys
from collections import defaultdict

import pysam

GC = "/media/tansel/PHEAVEN2/GeneChords"
R = f"{GC}/results/sorf"
B = "/media/tansel/SSDExtea/riboseq"
Q = "/media/tansel/SSDExtea/e12/query"
TC = "/media/tansel/SSDExtea/e12/transcode/Ribo-seq_ORFs.all.faa"
sys.path.insert(0, f"{GC}/bench/independent_validation/riboseq_e8")
import e8_tests as E  # noqa: E402

MIN_NT = 30
COMP = str.maketrans("ACGTN", "TGCAN")
CODE = {}
_b, _a = "TCAG", "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
for i, x in enumerate(_b):
    for j, y in enumerate(_b):
        for k, z in enumerate(_b):
            CODE[x + y + z] = _a[16 * i + 4 * j + k]


def translate(s):
    p = "".join(CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3))
    return p.split("*")[0]


def universes():
    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    rec = set(json.load(open(f"{R}/sorf_e8_riboseq.json"))["cohorts"]["cd8"]["dropped_reclassified"])
    t_uni = [g for g in e2["universe"] if g not in rec]
    e1 = json.load(open(f"{E.GC}/results/tahoe_noncoding_members.json"))
    c_uni = [x["gene"] for x in e1["candidates"]]
    return {"cd8": (set(e2["primary_set_2of3"]), t_uni), "sw480": (set(e1["primary_set_2of3"]), c_uni)}


def keep(gid, orf_type):
    return not (E.id2type.get(gid) == "protein_coding" and orf_type == "annotated")


def ribocode_orfs(path, ids):
    out = []
    with open(path) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        pcol = next(c for c in rd.fieldnames if c.lower() in ("adjusted_pval", "pval_combined"))
        for r in rd:
            gid = E.bare(r["gene_id"])
            if gid in ids and float(r[pcol]) < E.MAX_P and keep(gid, r["ORF_type"]):
                aa = r["AAseq"].rstrip("*")
                if aa:
                    out.append((ids[gid], "RiboCode", r["ORF_ID"], aa))
    return out


def ribotricer_orfs(path, ids, fa):
    blocks = {}
    with open(f"{B}/ribotricer/v45_candidate_orfs.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if E.bare(r["gene_id"]) in ids:
                blocks[r["ORF_ID"]] = (r["chrom"], r["strand"], r["coordinate"])
    out = []
    csv.field_size_limit(10 ** 9)
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            gid = E.bare(r["gene_id"])
            if gid not in ids or r["status"] != "translating" or int(r["length"]) < MIN_NT:
                continue
            if not keep(gid, r["ORF_type"]) or r["ORF_ID"] not in blocks:
                continue
            chrom, strand, coord = blocks[r["ORF_ID"]]
            seq = "".join(fa.fetch(chrom, int(s) - 1, int(e)).upper()
                          for s, e in (x.split("-") for x in coord.split(",")))
            if strand == "-":
                seq = seq.translate(COMP)[::-1]
            aa = translate(seq)
            if aa:
                out.append((ids[gid], "Ribotricer", r["ORF_ID"], aa))
    return out


def positive_control():
    out, hdr = [], None
    for line in open(TC):
        line = line.rstrip("\n")
        if line.startswith(">"):
            hdr = line[1:]
        elif hdr:
            tier = re.search(r"peptide_support=(\S+)", hdr).group(1)
            if tier in ("peptidein_nonhla", "nonhla_only"):
                out.append((hdr.split(":")[1], f"TransCODE_{tier}", hdr.split()[0], line.rstrip("*")))
            hdr = None
    return out


def main():
    os.makedirs(Q, exist_ok=True)
    fa = pysam.FastaFile(f"{B}/ref/genome.fa")
    pc = positive_control()
    rec = {"task": "E12b query ORFs", "prereg": "results/sorf/PREREG.md, E12b", "positive_control_orfs": len(pc),
           "cohorts": {}}
    paths = {"cd8": (E.COHORTS["cd8"]["ribocode"], f"{B}/ribotricer/cd8_translating_ORFs.tsv"),
             "sw480": (E.COHORTS["sw480"]["ribocode"], f"{B}/ribotricer/sw480_translating_ORFs.tsv")}
    for c, (cands, uni) in universes().items():
        ids = {}
        for g in uni:
            for i in E.to_ids(g):
                ids[E.bare(i)] = g
        orfs = ribocode_orfs(paths[c][0], ids) + ribotricer_orfs(paths[c][1], ids, fa)
        seqs = {}
        for g, src, oid, aa in orfs:
            seqs.setdefault(aa, []).append((g, src, oid))
        genes = defaultdict(set)
        with open(f"{Q}/{c}_query.fa", "w") as f:
            for n, (aa, who) in enumerate(sorted(seqs.items(), key=lambda x: x[1][0])):
                g = who[0][0]
                tag = "chord" if g in cands else "universe"
                f.write(f">q{n}|{c}|{tag}|{g}|{';'.join(sorted({w[1] for w in who}))}\n{aa}\n")
                for w in who:
                    genes[tag].add(w[0])
            for n, (g, src, oid, aa) in enumerate(pc):
                f.write(f">pc{n}|{c}|control|{g}|{src}\n{aa}\n")
        rec["cohorts"][c] = {"orfs": len(orfs), "unique_sequences": len(seqs),
                             "chord_genes_with_orfs": len(genes["chord"]),
                             "universe_genes_with_orfs": len(genes["universe"]),
                             "chord_genes": sorted(genes["chord"])}
    json.dump(rec, open(f"{R}/sorf_e12b_queries.json", "w"), indent=1)
    print(json.dumps({c: {k: v for k, v in x.items() if k != "chord_genes"} for c, x in rec["cohorts"].items()}))


if __name__ == "__main__":
    main()
