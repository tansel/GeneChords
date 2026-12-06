"""E12b step 3: summarise the PepQuery runs as registered in results/sorf/PREREG.md ("E12b").

Endpoint: a gene with at least one confident peptide (PepQuery's own call, which requires the PSM to beat every
reference-protein and modified-peptide explanation and the random-peptide p threshold). Chord genes are compared with
the rest of their universe by two-sided Fisher test, descriptively. TransCODE non-HLA ORFs are the positive control.

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords with the riboseq env python -I.
Out: results/sorf/sorf_e12b_pepquery.json
"""
import csv, glob, json, os
from collections import defaultdict

from scipy.stats import fisher_exact

GC = "/media/tansel/PHEAVEN2/GeneChords"
R = f"{GC}/results/sorf"
RUNS = "/media/tansel/SSDExtea/e12/runs"
Q = "/media/tansel/SSDExtea/e12/query"
DATASETS = {"cd8": {"test_cd8_deep29": "Deep_29_healthy_human_tissues_PXD010154", "cd8_immpres": "ImmPRes PXD063325"},
            "sw480": {f"sw480_{s}_m{i}": d for s, d in [("ccle", "CCLE_proteome_MSV000085836"),
                                                          ("cptac_pnnl", "CPTAC_Prospective_Colon_PNNL_Proteome_PDC000116"),
                                                          ("cptac_vu", "CPTAC_Prospective_Colon_VU_Proteome_PDC000109"),
                                                          ("cptac_tcga", "CPTAC_TCGA_Colon_Cancer_Proteome_PDC000111")]
                      for i in range(6)}}
# The SW480 runs take peptide input in mass chunks (e12b_mass_chunks.py); their peptides map to query proteins through
# PepQuery's own digest of the registered protein query.
DIGEST = {"sw480": "/media/tansel/SSDExtea/e12/chunks/pep2pro_sw480_digest.txt"}


def queries(c):
    out = {}
    for line in open(f"{Q}/{c}_query.fa"):
        if line.startswith(">"):
            f = line[1:].strip().split("|")
            out[f[0]] = {"tag": f[2], "gene": f[3], "source": f[4]}
    return out


def read_run(path, q, digest=None):
    """psm_rank.txt carries no protein column; pep2pro.txt beside it, or the digest for peptide-input runs, maps each
    peptide to its query proteins."""
    pep2pro = defaultdict(set)
    with open(digest or os.path.join(os.path.dirname(path), "pep2pro.txt")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            for pid in r["protein"].split(";"):
                pep2pro[r["peptide"]].add(pid.split("|")[0])
    hits = defaultdict(set)  # (tag, gene) -> confident peptides
    psms = defaultdict(int)  # (tag, gene) -> confident PSMs
    rows = 0
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows += 1
            if r["confident"].lower() != "yes":
                continue
            for pid in pep2pro.get(r["peptide"], ()):
                if pid in q:
                    hits[(q[pid]["tag"], q[pid]["gene"])].add(r["peptide"])
            for k in {(q[x]["tag"], q[x]["gene"]) for x in pep2pro.get(r["peptide"], ()) if x in q}:
                psms[k] += 1
    return rows, os.path.basename(digest) if digest else "pep2pro.txt", hits, psms


def main():
    res = {"task": "E12b: PepQuery 2.0.2 search of public MS data for the ORFs called on the chord genes",
           "prereg": "results/sorf/PREREG.md, E12b", "cohorts": {}}
    for c, runs in DATASETS.items():
        q = queries(c)
        genes = {t: {v["gene"] for v in q.values() if v["tag"] == t} for t in ("chord", "universe", "control")}
        allhits, per_run = defaultdict(set), {}
        for run, name in runs.items():
            found = glob.glob(f"{RUNS}/{run}/**/psm_rank.txt", recursive=True)  # PepQuery nests it per dataset
            p = found[0] if len(found) == 1 else None
            if p is None:
                per_run[run] = {"dataset": name, "status": "not run or no output"}
                continue
            rows, pcol, hits, psms = read_run(p, q, DIGEST.get(c))
            per_run[run] = {"dataset": name, "psm_rows": rows, "peptide_map": pcol,
                            "confident_genes": {t: sorted(g for (tt, g) in hits if tt == t)
                                                for t in ("chord", "universe", "control")},
                            "confident_peptides": {f"{t}|{g}": sorted(v) for (t, g), v in hits.items()},
                            "confident_psms": {f"{t}|{g}": n for (t, g), n in psms.items()},
                            "psm_rank": os.path.relpath(p, RUNS)}
            for k, v in hits.items():
                allhits[k] |= v
        hit = {t: sorted(g for (tt, g) in allhits if tt == t) for t in genes}
        a, b = len(hit["chord"]), len(genes["chord"])
        cc, d = len(hit["universe"]), len(genes["universe"])
        p = fisher_exact([[a, b - a], [cc, d - cc]])[1] if b and d else None
        res["cohorts"][c] = {"runs": per_run, "genes_queried": {t: len(v) for t, v in genes.items()},
                             "genes_with_confident_peptide": {t: len(v) for t, v in hit.items()},
                             "genes_hit": hit, "chord_vs_rest_fisher_p_two_sided": p}
    json.dump(res, open(f"{R}/sorf_e12b_pepquery.json", "w"), indent=1)
    print(json.dumps({c: {k: v for k, v in x.items() if k != "runs"} for c, x in res["cohorts"].items()}, indent=1))


if __name__ == "__main__":
    main()
