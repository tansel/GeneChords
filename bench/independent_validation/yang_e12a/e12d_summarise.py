"""E12d: summarise the Sage raw-file searches as registered in results/sorf/PREREG.md ("E12d").

Novel class: target peptides whose every protein is a query or entrapment ORF, and which match no GENCODE v45 or
contaminant sequence with I and L treated as one residue; decoys of query and entrapment ORFs form the class decoys.
Within that class each peptide keeps its best Sage discriminant score, and a class q-value is the running ratio of
decoys to targets from the top score down, made monotone. A novel peptide passes at class q of at most 0.01 with at
least one PSM at spectrum q of at most 0.01. Entrapment passes estimate the chance rate.

Run on gpucampus1 with the riboseq env python -I.   Out: results/sorf/sorf_e12d_raw_search.json
"""
import csv, glob, json, os
from collections import defaultdict

from scipy.stats import fisher_exact

GC = "/media/tansel/PHEAVEN2/GeneChords"
E = "/media/tansel/FastData/e12d"
DB = f"{E}/db/e12d_sw480.fasta"
Q_MAX = 0.01


def read_db():
    seqs, meta = {}, {}
    name = None
    for line in open(DB):
        line = line.rstrip()
        if line.startswith(">"):
            name = line[1:]; seqs[name] = []
        else:
            seqs[name].append(line)
    known = []
    for n, s in seqs.items():
        s = "".join(s)
        if n.startswith(("ref|", "contam|")):
            known.append(s.replace("I", "L"))
        else:
            f = n.split("|")  # query|q0|sw480|chord|GENE|callers   entrap|enq0|sw480|entrap|GENE|callers
            meta[n] = {"kind": f[0], "tag": f[3], "gene": f[4]}
    return "\n".join(known), meta


def novel_kind(proteins, meta, decoy):
    """'query' or 'entrap' when every protein of the peptide is one; None otherwise."""
    kinds = set()
    for p in proteins:
        p = p[len("rev_"):] if decoy and p.startswith("rev_") else p
        if p not in meta:
            return None
        kinds.add(meta[p]["kind"])
    return kinds.pop() if len(kinds) == 1 else None


def read_run(res, known, meta):
    """Best discriminant score per novel-class peptide, and its PSM counts, for one Sage results file."""
    best, psm_ok, tot = {}, defaultdict(int), defaultdict(int)
    with open(res) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            decoy = r["label"] == "-1"
            tot["decoy" if decoy else "target"] += 1
            kind = novel_kind(r["proteins"].split(";"), meta, decoy)
            if kind is None:
                continue
            pep = "".join(c for c in r["peptide"] if c.isalpha())
            if not decoy and pep.replace("I", "L") in known:
                continue
            key, s = (pep, decoy), float(r["sage_discriminant_score"])
            if key not in best or s > best[key][0]:
                best[key] = (s, kind, r["proteins"])
            if float(r["spectrum_q"]) <= Q_MAX:
                psm_ok[key] += 1
    return best, psm_ok, dict(tot)


def class_q(best, psm_ok, meta, genes):
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
    qv, t, d = [], 0, 0
    for (pep, decoy), _ in ranked:
        d += decoy; t += not decoy
        qv.append(d / max(t, 1))
    for i in range(len(qv) - 2, -1, -1):
        qv[i] = min(qv[i], qv[i + 1])
    passing = [(pep, v) for ((pep, decoy), v), q in zip(ranked, qv)
               if not decoy and q <= Q_MAX and psm_ok[(pep, False)] > 0]
    hits = defaultdict(set)
    for pep, (s, kind, prots) in passing:
        for p in prots.split(";"):
            m = meta[p]
            if m["kind"] == "query":
                hits[(m["tag"], m["gene"])].add(pep)
    return {"novel_class_peptides": {"target": t, "decoy": d},
            "passing_novel_peptides": {"query": sum(v[1] == "query" for _, v in passing),
                                       "entrapment": sum(v[1] == "entrap" for _, v in passing)},
            "genes_hit": {tg: sorted(g for (tt, g) in hits if tt == tg) for tg in genes},
            "peptides": {f"{tt}|{g}": sorted(v) for (tt, g), v in hits.items()},
            "psms_at_q": {pep: psm_ok[(pep, False)] for pep, v in passing},
            "entrapment_peptides": sorted(pep for pep, v in passing if v[1] == "entrap")}


def main():
    known, meta = read_db()
    genes = {t: {m["gene"] for m in meta.values() if m["kind"] == "query" and m["tag"] == t}
             for t in ("chord", "universe", "control")}
    out = {"task": "E12d: Sage search of raw files for the SW480 ORFs", "prereg": "results/sorf/PREREG.md, E12d",
           "db": json.load(open(f"{E}/db/e12d_db.json")), "genes_queried": {k: len(v) for k, v in genes.items()},
           "datasets": {}}
    for ds in ("ccle",):
        pooled, pooled_ok, per_plex = {}, defaultdict(int), {}
        files = sorted(glob.glob(f"{E}/runs/{ds}_p*/results.sage.tsv"))
        for res in files:
            run = os.path.basename(os.path.dirname(res))
            best, ok, tot = read_run(res, known, meta)
            per_plex[run] = {"psm_rows": tot, **class_q(best, ok, meta, genes)}
            for k, v in best.items():
                if k not in pooled or v[0] > pooled[k][0]:
                    pooled[k] = v
            for k, n in ok.items():
                pooled_ok[k] += n
        res = class_q(pooled, pooled_ok, meta, genes)
        hit = res["genes_hit"]
        a, b = len(hit["chord"]), len(genes["chord"])
        c, d = len(hit["universe"]), len(genes["universe"])
        res.update({"plexes_searched": len(files), "genes_with_passing_peptide": {k: len(v) for k, v in hit.items()},
                    "chord_vs_rest_fisher_p_two_sided": fisher_exact([[a, b - a], [c, d - c]])[1] if b and d else None,
                    "per_plex": per_plex})
        out["datasets"][ds] = res
    json.dump(out, open(f"{GC}/results/sorf/sorf_e12d_raw_search.json", "w"), indent=1)
    print(json.dumps({ds: {k: v for k, v in r.items() if k != "per_plex"} for ds, r in out["datasets"].items()},
                     indent=1)[:8000])


if __name__ == "__main__":
    main()
