"""E12a addendum: do the Yang et al. 2025 peptides that match no GENCODE v45 transcript, and carry genomic
coordinates in their accession, overlap a gene of the T-cell or cancer universe? Adds the answer to
results/sorf/sorf_e12a_yang.json under "unmatched_with_coordinates". Descriptive; not part of the E12a test.

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords with the riboseq env python -I.
"""
import gzip, json, re, sys

GC = "/media/tansel/PHEAVEN2/GeneChords"
R = f"{GC}/results/sorf"
GTF = "/media/tansel/SSDExtea/riboseq/ref/gencode.v45.primary_assembly.annotation.gtf.gz"
sys.path.insert(0, f"{GC}/bench/independent_validation/riboseq_e8")
import e8_tests as E  # noqa: E402


def main():
    a = json.load(open(f"{R}/sorf_e12a_yang.json"))
    y = json.load(open(f"{R}/yang2025_microprotein_peptides.json"))["peptides"]
    un = {p for p, v in a["per_peptide"].items() if v["unmatched"]}
    loci = []
    for r in y:
        if r["peptide"].replace("I", "L") not in un:
            continue
        for acc in r["accessions"].split(";"):
            m = re.match(r"([^|]+)\|(chr[^|]+)\|(\d+)\|(\d+)\|", acc)
            if m:
                loci.append((r["peptide"], m.group(1), m.group(2), int(m.group(3)), int(m.group(4))))
    genes = {}
    with gzip.open(GTF, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            gid = re.search(r'gene_id "([^".]+)', p[8]).group(1)
            genes[gid] = (p[0], int(p[3]), int(p[4]))
    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    e1 = json.load(open(f"{E.GC}/results/tahoe_noncoding_members.json"))
    sets = {"tcell_universe": e2["universe"], "tcell_candidates": e2["primary_set_2of3"],
            "cancer_universe": [x["gene"] for x in e1["candidates"]], "cancer_candidates": e1["primary_set_2of3"]}
    hits = {}
    for name, gl in sets.items():
        h = []
        for g in gl:
            for i in E.to_ids(g):
                c = genes.get(E.bare(i))
                if not c:
                    continue
                for pep, tx, ch, s, e in loci:
                    if ch == c[0] and s <= c[2] and e >= c[1]:
                        h.append({"gene": g, "peptide": pep, "locus": tx})
        hits[name] = h
    a["unmatched_with_coordinates"] = {
        "peptides": len({x[0] for x in loci}), "novel_loci_MSTRG": len({x[0] for x in loci if x[1].startswith("MSTRG")}),
        "ensembl_loci": len({x[0] for x in loci if x[1].startswith("ENST")}), "overlaps": hits}
    json.dump(a, open(f"{R}/sorf_e12a_yang.json", "w"), indent=1)
    print(json.dumps(a["unmatched_with_coordinates"], indent=1))


if __name__ == "__main__":
    main()
