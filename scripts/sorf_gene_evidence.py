"""Translation evidence for every gene symbol, as one table for E6 and E7.

E4 and E10 score evidence only for their candidate sets and universes. E6 (what
standard filtering keeps) and E7 (ablation) need it for every gene in a dataset,
looked up by the symbol the dataset uses. This writes one row per symbol known to
GENCODE v45 or v50, plus retired symbols bridged through HGNC, with the gene id it
maps to and each evidence flag, all computed by the E4 and E10 code imported
unchanged.

Output: results/sorf/sorf_gene_evidence.tsv.gz
Run: python3 sorf_gene_evidence.py
"""
import gzip, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sorf_utr_lookup as utr  # noqa: E402  (imports sorf_lookup as utr.e4)
import sorf_hgnc  # noqa: E402

e4 = utr.e4
gencode_syms = set(e4.sym2id)
added = sorf_hgnc.extend(e4.sym2id)
COLS = ["peptide_any", "peptide_nonhla", "riboseq_any", "up_riboseq", "down_riboseq", "utr_peptide"]
n = 0
with gzip.open(f"{e4.R}/sorf_gene_evidence.tsv.gz", "wt") as out:
    out.write("\t".join(["symbol", "gene_id", "gene_name", "gene_type", "via", "hgnc_locus_type"] + COLS) + "\n")
    for sym in sorted(e4.sym2id):
        via = "gencode" if sym in gencode_syms else added[sym][0]
        lt = "" if sym in gencode_syms else ";".join(added[sym][3])
        for gid in sorted(e4.sym2id[sym]):
            ev = e4.evidence(gid)
            uv = utr.evidence(gid)
            row = [ev["peptide_any"], ev["peptide_nonhla"], ev["riboseq_any"],
                   uv["up_riboseq"], uv["down_riboseq"], uv["utr_peptide"]]
            out.write("\t".join([sym, gid, e4.id2name.get(gid, ""), e4.id2type.get(gid, ""), via, lt]
                                + [str(int(x)) for x in row]) + "\n")
            n += 1
e4.log(f"wrote sorf_gene_evidence.tsv.gz: {n:,} rows, {len(added):,} via HGNC")
