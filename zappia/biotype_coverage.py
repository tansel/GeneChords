"""What kinds of features does the Zappia et al. (2025) benchmark actually hold?

Their "all features" arm is the upper bound every selection method is scored
against, so what it contains bounds what the benchmark can conclude. This
measures, for each GENCODE v50 biotype, the fraction of its gene symbols present
in each benchmark universe, with the Tahoe-100M feature space alongside.

Coverage is measured against GENCODE rather than counted within each universe on
purpose. Roughly 6,200 symbols in the HLCA Immune universe are clone accessions
(AC000032.2) that do not match a current GENCODE symbol, and counting within the
universe would push the lncRNA share down by however many of those are lncRNA.
Measuring coverage of GENCODE can only understate a universe, never overstate
it, so the low rows are a floor.

This measures annotation coverage, not detection. Tahoe quantifies 62,710
features but the non-coding sweep ran on a common detection set of 17,829.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/biotype_coverage.py
Out: zappia/biotype_coverage.json
"""

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/tansel/Dev/bioask")

import numpy as np
import pandas as pd
from bioask import loci

HERE = Path(__file__).parent
TAHOE_BIOTYPES = HERE.parent / "cache" / "gene_biotypes.npz"

BIOTYPES = [
    "protein_coding",
    "lncRNA",
    "processed_pseudogene",
    "unprocessed_pseudogene",
    "transcribed_unprocessed_pseudogene",
    "snoRNA",
    "snRNA",
    "miRNA",
    "misc_RNA",
]
DATASETS = ["HLCAImmune", "scIBPancreas", "neurips"]


def main():
    loci._load()
    by_bt = collections.defaultdict(set)
    for g in loci._G:
        if g["name"]:
            by_bt[g["biotype"]].add(g["name"])

    universes = {"Tahoe": set(np.load(TAHOE_BIOTYPES, allow_pickle=True)["genes"].tolist())}
    for ds in DATASETS:
        f = pd.read_csv(HERE / f"features-{ds}.tsv", sep="\t")
        universes[ds] = set(f.loc[f["all"].astype(bool), "Feature"])

    cols = ["Tahoe"] + DATASETS
    out = {"universe_sizes": {c: len(universes[c]) for c in cols}, "coverage": {}}

    print(f"{'GENCODE biotype':36s} {'in GENCODE':>10s} " + " ".join(f"{c:>13s}" for c in cols))
    for b in BIOTYPES:
        s = by_bt[b]
        row = {"n_in_gencode": len(s)}
        line = f"{b:36s} {len(s):10d} "
        for c in cols:
            n = len(s & universes[c])
            row[c] = {"n": n, "pct": round(100 * n / len(s), 1)}
            line += f" {n:6d} {100 * n / len(s):5.1f}%"
        out["coverage"][b] = row
        print(line)

    print()
    for c in cols:
        print(f"{c:14s} universe {len(universes[c]):6d}")

    with open(HERE / "biotype_coverage.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / 'biotype_coverage.json'}")


if __name__ == "__main__":
    main()
