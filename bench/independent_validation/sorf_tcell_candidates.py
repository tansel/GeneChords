"""E2 of the micropeptides plan: the T-cell lncRNA candidate and universe tables.

Section 2.4 of the T-cell paper ranks the lncRNAs detected in at least 5% of
cells in each SMART-seq2 cohort by Kruskal-Wallis H across T-cell types and
looks at the top forty. This reuses load() and the same filters from
lncrna_replication_xcohort.py, imported rather than copied, and writes every
scored lncRNA with its H, rank, detection and mean log-CPM per cohort, so the
sORF lookup can match a null on detection and expression.

CHECK FIRST. The antisense count in each cohort's top forty must equal the
published lncrna_xcohort_replication.csv (34, 29, 33). If not, no table is
written.

Sets for the lookup:
  primary   in the top forty of at least two of the three cohorts
  union     in the top forty of any cohort
  pairs     overlap-controlled sense-antisense pairs: overlap fraction under
            0.05 and rho at least 0.5 in antisense_overlap_control.csv
            (LEF1-AS1 and NFYC-AS1)
  universe  every lncRNA scored in any cohort

Run: ~/miniconda3/envs/deepmapper/bin/python sorf_tcell_candidates.py
Out: results/sorf/tcell_lncrna_candidates.json
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kruskal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lncrna_replication_xcohort as x  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "results", "sorf")
PUBLISHED = {"GSE99254_NSCLC": 34, "GSE98638_HCC": 29, "GSE108989_CRC": 33}


def score(cohort):
    X, sym, typ = x.load(cohort)
    vc = pd.Series(typ).value_counts()
    types = vc[vc >= 50].index.tolist()
    keep = np.isin(typ, types)
    X, typ = X[keep], typ[keep]
    is_lnc = np.array([bool(x.LNC.match(g)) for g in sym])
    det = (X > 0).mean(0)
    mean = X.mean(0)
    use = is_lnc & (det >= 0.05)
    groups = {t: np.where(typ == t)[0] for t in types}
    eff = []
    for j in np.where(use)[0]:
        try:
            h, _ = kruskal(*[X[groups[t], j] for t in types])
        except ValueError:
            h = 0.0
        eff.append((j, h))
    eff.sort(key=lambda e: e[1], reverse=True)
    rows = [{"gene": str(sym[j]), "H": round(float(h), 3), "rank": r + 1,
             "detect": round(float(det[j]), 5), "mean_logcpm": round(float(mean[j]), 5),
             "top40": r < 40} for r, (j, h) in enumerate(eff)]
    n_as = sum(bool(x.AS.match(r["gene"])) for r in rows[:40])
    print(f"[{cohort}] cells={int(keep.sum())} types={types} lncRNAs={len(rows)} "
          f"antisense in top 40: {n_as} (published {PUBLISHED[cohort]})", flush=True)
    return rows, n_as, int(keep.sum()), types


def main():
    per, check = {}, {}
    for c in x.COHORTS:
        rows, n_as, n_cells, types = score(c)
        per[c] = {"n_cells": n_cells, "types": types, "lncrnas": rows}
        check[c] = {"antisense_top40": n_as, "published": PUBLISHED[c]}
    bad = [c for c, v in check.items() if v["antisense_top40"] != v["published"]]
    os.makedirs(OUT, exist_ok=True)
    if bad:
        json.dump({"check": check, "failed": bad},
                  open(os.path.join(OUT, "tcell_lncrna_candidates_FAILED_CHECK.json"), "w"), indent=2)
        raise SystemExit(f"ABORT: did not reproduce {bad}; no table written")
    n_top = {}
    for c in per:
        for r in per[c]["lncrnas"]:
            if r["top40"]:
                n_top[r["gene"]] = n_top.get(r["gene"], 0) + 1
    ov = pd.read_csv(os.path.join(HERE, "antisense_overlap_control.csv"))
    pairs = ov[(ov.overlap_frac < 0.05) & (ov.rho >= 0.5) & (ov.note.isna())]
    universe = sorted({r["gene"] for c in per for r in per[c]["lncrnas"]})
    res = {"task": "E2 micropeptides: T-cell lncRNA candidates",
           "source": "lncrna_replication_xcohort.py load() and filters (detected in >=5% of cells, "
                     "T-cell types with >=50 cells, Kruskal-Wallis H across types)",
           "reproduction_check": check,
           "primary_set_2of3": sorted(g for g, n in n_top.items() if n >= 2),
           "union_set": sorted(n_top),
           "pairs_set": pairs.antisense.tolist(),
           "pairs_rule": "antisense_overlap_control.csv: overlap_frac < 0.05, rho >= 0.5, coordinates found",
           "universe": universe, "n_universe": len(universe),
           "overlap_control": ov.where(ov.notna(), None).to_dict("records"),
           "cohorts": per}
    path = os.path.join(OUT, "tcell_lncrna_candidates.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"wrote {path}: {len(res['primary_set_2of3'])} in 2 of 3 cohorts, "
          f"{len(res['union_set'])} in any, pairs {res['pairs_set']}, universe {len(universe)}")


if __name__ == "__main__":
    main()
