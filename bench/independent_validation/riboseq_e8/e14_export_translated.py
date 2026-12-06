"""E14, stage 1: export the genes ribosomes translate in CD8 and SW480, for the filtering test.

Registered in results/sorf/PREREG.md ("E14", 23 November 2026) before any count. Uses the E8 RiboCode and ribotricer
call tables unchanged, with E8's rule: an ORF of at least 10 codons on any transcript of the gene, the annotated CDS of
a protein-coding gene not counting. Writes the per-gene calls, the GENCODE v45 gene type and name, the canonical
transcript length and the symbol map, so stage 2 can run in the deepmapper env without parsing GENCODE again.

Run on gpucampus1 in the riboseq env, from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/riboseq_e8/e14_export_translated.py
Out: results/sorf/e14_translated_genes.json
"""
import json, sys

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords/bench/independent_validation/riboseq_e8")
import e8_tests as E  # parses GENCODE v45 on import; main() is not run
import e8_ribotricer as RT

OUT = f"{E.R}/e14_translated_genes.json"


def main():
    res = {"task": "E14 stage 1: translated genes per cohort, E8 call rule",
           "prereg": "results/sorf/PREREG.md, E14 (23 November 2026)",
           "gene_type": E.id2type, "gene_name": E.id2name, "canonical_length": E.length,
           "sym2id": {s: sorted(v) for s, v in E.sym2id.items()},
           "e4map": {s: sorted(v) for s, v in E.E4MAP.items()}, "cohorts": {}}
    for c in ("cd8", "sw480"):
        cfg = E.COHORTS[c]
        E.log(f"cohort {c}")
        rc = E.ribocode_calls(cfg["ribocode"])
        tc = RT.tricer_calls(f"{RT.T}/{c}_translating_ORFs.tsv")
        res["cohorts"][c] = {
            "ribocode_table": cfg["ribocode"], "ribotricer_table": f"{RT.T}/{c}_translating_ORFs.tsv",
            "ribocode": sorted(g for g in rc if E.translated(g, rc)),
            "ribotricer": sorted(g for g in tc if RT.translated(g, tc))}
        E.log(f"   translated genes: RiboCode {len(res['cohorts'][c]['ribocode']):,}, "
              f"ribotricer {len(res['cohorts'][c]['ribotricer']):,}")
    json.dump(res, open(OUT, "w"))
    E.log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
