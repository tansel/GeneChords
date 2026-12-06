"""E14 post hoc, not registered: bridge retired symbols in the T-cell gene lists through HGNC.

The registered E14 run maps each dataset gene name to GENCODE v45 ids through the symbol map of stage 1. The 2018
SMART-seq2 tables use some symbols HGNC has since retired (LRRC75A-AS1 is now SNHG29), and those names map to
nothing, so a translated gene can sit in the table and count as missing. This check adds, for every unmapped name,
the approved HGNC gene listing it as a previous symbol, or as an alias when the alias points at one approved gene
(the rule of scripts/sorf_hgnc.py), then reruns the chain counts and the matched test with the bridged ids. Same
pipeline, matching, draws and seed as the registered run. Written 23 November 2026 after the per-gene rerun.

Run on gpucampus1 in the deepmapper env, from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/deepmapper/bin/python bench/independent_validation/sorf_e14_posthoc_hgnc.py
Out: results/sorf/sorf_e14_posthoc_hgnc.json
"""
import json, os, sys
from collections import defaultdict
import numpy as np
from anndata import AnnData

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sorf_e14_filtering as F  # noqa: E402  (its main() is not run)

HGNC = f"{F.ROOT}/data/sorf/hgnc/hgnc_complete_set.txt"
OUT = f"{F.R}/sorf_e14_posthoc_hgnc.json"


def hgnc_bridge():
    prev, alias = defaultdict(set), defaultdict(set)
    with open(HGNC) as fh:
        cols = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = dict(zip(cols, line.rstrip("\n").split("\t")))
            gid = r.get("ensembl_gene_id", "")
            if r.get("status") != "Approved" or not gid.startswith("ENSG"):
                continue
            for s in r.get("prev_symbol", "").strip('"').split("|"):
                if s.strip():
                    prev[s.strip().upper()].add(gid)
            for s in r.get("alias_symbol", "").strip('"').split("|"):
                if s.strip():
                    alias[s.strip().upper()].add(gid)
    return prev, alias


def main():
    prev, alias = hgnc_bridge()
    rng = np.random.default_rng(F.SEED)
    res = {"task": "E14 post hoc: HGNC bridge for retired symbols in the T-cell gene lists",
           "note": "post hoc, not registered", "hgnc_file": HGNC, "datasets": {}}
    for c in F.x.COHORTS:
        X, sym, _ = F.x.load(c)
        ad = AnnData(X=X.astype(np.float32))
        ad.var_names = [str(s) for s in sym]
        ad.var_names_make_unique()
        names, step, minimal, mean = F.chain(ad)
        ids, how = [], {}
        for g in names:
            i = F.ids_of(g)
            if not i:
                u = g.upper()
                if u in prev:
                    i, how[g] = set(prev[u]), "previous symbol"
                elif len(alias.get(u, ())) == 1:
                    i, how[g] = set(alias[u]), "unique alias"
            ids.append(i)
        cls = np.array([F.klass_of_ids(i) for i in ids])
        present = set().union(*ids)
        kept = step == "kept"
        out = {"names_bridged": len(how), "unmapped_after_bridge": int((cls == "unmapped").sum()), "callers": {}}
        for caller in ("ribocode", "ribotricer"):
            T = F.TRANSLATED["cd8"][caller]
            trans = np.array([bool(i & T) for i in ids])
            k = "noncoding"
            m = cls == k
            v45 = {g for g in T if F.GTYPE.get(g) != "protein_coding"}
            recovered = [{"name": str(names[j]), "how": how[names[j]], "ids": sorted(ids[j]),
                          "approved": sorted(F.GNAME.get(i, i) for i in ids[j]), "step": str(step[j]),
                          "minimal": bool(minimal[j])}
                         for j in np.where(m & trans)[0] if names[j] in how]
            out["callers"][caller] = {
                "translated": dict(F.counts(m & trans, step, minimal), absent=len(v45 - present),
                                   v45_translated=len(v45)),
                "recovered_by_bridge": recovered,
                "test": F.matched_test(trans, m, minimal, kept, mean, rng)}
            t = out["callers"][caller]
            F.log(f"{c} {caller}: bridged names {len(how)}, translated non-coding now {t['translated']['n']} "
                  f"(absent {t['translated']['absent']}), recovered {len(recovered)}, test {t['test'].get('reading')}")
        res["datasets"][c] = out
    json.dump(res, open(OUT, "w"), indent=1)
    F.log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
