"""How Zappia et al. (2025) feature selection treats ribosomal-protein genes.

Reads the selected-feature tables published with the benchmark
(figshare 10.6084/M9.figshare.C.7521966, article 26390944) and asks, for every
method the benchmark ran, what fraction of the ribosomal-protein genes present
in the dataset it kept.

The gene definition is the one used in the T cell paper, taken verbatim from
bench/review_controls.py, so the two numbers are directly comparable.

Run: python3 zappia/rp_retention.py
Out: zappia/rp_retention.json  (+ a table on stdout)
"""

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
# Pseudogenes carry a P-plus-digits suffix (RPL7P9). The paper's 186-gene count
# comes from a matrix whose var_names were already unique gene symbols, so the
# same exclusion is applied here rather than silently inflating the denominator.
PSEUDO = re.compile(r"P\d+$")

DATASETS = ["scIBPancreas", "HLCAImmune", "neurips"]


def load(name):
    df = pd.read_csv(HERE / f"features-{name}.tsv", sep="\t")
    df = df.set_index("Feature")
    return df.astype(bool)


def main():
    out = {}
    for name in DATASETS:
        df = load(name)
        universe = df.index[df["all"]]
        is_rp = pd.Series(
            [bool(RIBO.match(g)) and not PSEUDO.search(g) for g in universe],
            index=universe,
        )
        rp_genes = list(universe[is_rp])
        n_rp = len(rp_genes)

        rows = []
        for method in df.columns:
            if method == "all":
                continue
            sel = df.loc[universe, method]
            n_sel = int(sel.sum())
            if n_sel == 0:
                continue
            n_rp_sel = int((sel & is_rp).sum())
            base = n_sel / len(universe)
            rp_rate = n_rp_sel / n_rp if n_rp else float("nan")
            rows.append(
                {
                    "method": method,
                    "n_selected": n_sel,
                    "n_rp_selected": n_rp_sel,
                    "rp_retained_frac": round(rp_rate, 4),
                    "expected_if_random": round(base, 4),
                    "enrichment": round(rp_rate / base, 2) if base else None,
                }
            )

        out[name] = {
            "n_genes_in_universe": len(universe),
            "n_ribosomal_in_universe": n_rp,
            "ribosomal_genes": rp_genes,
            "methods": sorted(rows, key=lambda r: r["rp_retained_frac"]),
        }

        print(f"\n===== {name} =====")
        print(f"universe: {len(universe)} genes, {n_rp} ribosomal-protein genes")
        print(
            f"{'method':38s} {'n_sel':>6s} {'RP kept':>8s} {'RP frac':>8s} {'enrich':>7s}"
        )
        for r in out[name]["methods"]:
            print(
                f"{r['method']:38s} {r['n_selected']:6d} "
                f"{r['n_rp_selected']:4d}/{n_rp:<3d} "
                f"{r['rp_retained_frac']:8.3f} {str(r['enrichment']):>7s}"
            )

    with open(HERE / "rp_retention.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / 'rp_retention.json'}")


if __name__ == "__main__":
    main()
