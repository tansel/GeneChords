"""E8 secondary caller: the E8 main tests with ribotricer calls in place of RiboCode.

Settings fixed in results/sorf/PREREG.md ("E8 secondary: ribotricer settings", 5 November 2026) before ribotricer
ran. Calls come from e8_ribotricer.sh. A gene counts as translated if ribotricer reports a translating ORF of at
least 30 nt on any of its transcripts; for protein-coding genes the annotated CDS does not count. The matched null
is e8_tests.run_set unchanged; for CD8 it also runs with snoRNA hosts removed (as S1b).

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/riboseq_e8/e8_ribotricer.py
Out: results/sorf/sorf_e8_ribotricer.json
"""
import csv, json, sys
from collections import defaultdict

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords/bench/independent_validation/riboseq_e8")
import e8_tests as E  # parses GENCODE v45 on import; main() is not run

T = f"{E.B}/ribotricer"
OUT = f"{E.R}/sorf_e8_ribotricer.json"
H = json.load(open(f"{E.R}/snorna_hosts_hgnc.json"))
HOSTS = {s.upper() for s in H["symbols"] + H["previous_symbols"]}
MIN_NT = 30


def tricer_calls(path):
    """gene id -> set of ORF types of translating ORFs of at least MIN_NT."""
    calls, n = defaultdict(set), 0
    csv.field_size_limit(10**9)
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["status"] != "translating" or int(r["length"]) < MIN_NT:
                continue
            calls[E.bare(r["gene_id"])].add(r["ORF_type"])
            n += 1
    E.log(f"   ribotricer: {n:,} translating ORFs of {MIN_NT} nt or more on {len(calls):,} genes ({path})")
    return calls


def translated(gid, calls):
    types = calls.get(gid, set())
    if E.id2type.get(gid) == "protein_coding":
        return bool(types - {"annotated"})
    return bool(types)


def main():
    res = {"task": "E8 secondary: ribotricer in place of RiboCode",
           "prereg": "results/sorf/PREREG.md, E8 secondary: ribotricer settings",
           "min_orf_nt": MIN_NT, "n_draws": E.N_DRAWS, "seed": E.SEED, "cohorts": {}}
    for c in ("cd8", "sw480"):
        cfg = E.COHORTS[c]
        E.log(f"cohort {c}")
        tc = tricer_calls(f"{T}/{c}_translating_ORFs.tsv")
        rc = E.ribocode_calls(cfg["ribocode"])
        gexpr, _ = E.expression(cfg["rna"])
        tr = lambda i: translated(i, tc)
        if c == "cd8":
            e2 = json.load(open(f"{E.R}/tcell_lncrna_candidates.json"))
            uni = [g for g in e2["universe"] if g not in E.RECLASSIFIED]
            cands, bt = e2["primary_set_2of3"], {g: "lncRNA" for g in uni}
        else:
            e1 = json.load(open(f"{E.GC}/results/tahoe_noncoding_members.json"))
            uni = [x["gene"] for x in e1["candidates"]]
            cands = e1["primary_set_2of3"]
            bt = {x["gene"]: ("lncRNA" if x["biotype"] == "lncRNA" else "other") for x in e1["candidates"]}
        out = {"main": E.run_set(f"ribotricer {c}", cands, uni, bt, tr, gexpr)}
        if c == "cd8":
            keep = [g for g in uni if g.upper() not in HOSTS]
            out["hosts_removed"] = E.run_set(f"ribotricer {c}, hosts removed", [g for g in cands if g.upper() not in HOSTS],
                                             keep, {g: bt.get(g) for g in keep}, tr, gexpr)
        per_gene = {}
        for g in cands:
            ids = sorted(E.to_ids(g))
            if ids:
                per_gene[g] = {"ribotricer": any(tr(i) for i in ids),
                               "ribocode": any(E.translated(i, rc) for i in ids),
                               "snorna_host": g.upper() in HOSTS}
        out["per_candidate"] = per_gene
        both = sum(v["ribotricer"] and v["ribocode"] for v in per_gene.values())
        out["agreement"] = {"both": both,
                            "ribocode_only": sum(v["ribocode"] and not v["ribotricer"] for v in per_gene.values()),
                            "ribotricer_only": sum(v["ribotricer"] and not v["ribocode"] for v in per_gene.values()),
                            "neither": sum(not v["ribocode"] and not v["ribotricer"] for v in per_gene.values())}
        E.log(f"   agreement {c}: {out['agreement']}")
        res["cohorts"][c] = out
        json.dump(res, open(OUT, "w"), indent=1)
    E.log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
