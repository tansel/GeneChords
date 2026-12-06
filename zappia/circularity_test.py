"""Does a selection method score better where it helped make the labels?

The HLCA labels were produced by clustering an scANVI embedding built from the
2,000 most highly variable genes chosen by batch-aware Cell Ranger selection
(Sikkema et al. 2023, Methods). The HLCA supplies three of the ten datasets in
Zappia et al. (2025), and `scanpy-cell_ranger-N2000-BatchTrue` is one of the
methods that benchmark scores.

If that circularity has a measurable effect, the arm resembling the selection
that built the labels should rank higher on the HLCA datasets than it does
elsewhere. Reed Breast gives a second, independent instance: its Leiden
clustering ran on an scVI embedding from 5,000 scanpy HVGs (default flavour,
which is `seurat`), so `scanpy-seurat-N2000` is the matching arm there.

The statistic is a method's mean percentile rank on the target datasets minus
its mean percentile rank on the others. Ranking happens within a dataset, so
differences in how hard the datasets are drop out. The same statistic is
computed for every method, which supplies the null: without it, a positive gap
for one method means nothing, since some method has to come top.

splat is excluded throughout. It is simulated, so it has definite ground truth
and no annotation circularity to detect.

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/circularity_test.py
Out: zappia/circularity_test.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent

HLCA = ["HLCA", "HLCAImmune", "HLCAEpithelial"]
REED = ["reedBreast"]
SIMULATED = ["splat"]

# Stated before looking at any gap: which arm matches the selection that
# produced each dataset's labels.
PREDICTIONS = [
    ("HLCA", HLCA, "scanpy-cell_ranger-N2000-BatchTrue"),
    ("reedBreast", REED, "scanpy-seurat-N2000-BatchFalse"),
]


def gaps(piv, target, label_metrics):
    """Mean percentile rank on target datasets minus mean on the rest."""
    scores = piv[label_metrics].mean(axis=1).unstack("Method")
    scores = scores.drop(index=SIMULATED, errors="ignore")
    pct = scores.rank(axis=1, pct=True)
    inside = pct.loc[pct.index.isin(target)].mean()
    outside = pct.loc[~pct.index.isin(target)].mean()
    return pd.DataFrame(
        {"inside": inside, "outside": outside, "gap": inside - outside}
    ).sort_values("gap", ascending=False)


def main():
    b = pd.read_csv(HERE / "benchmark.tsv", sep="\t")
    piv = b.groupby(["Dataset", "Method", "Metric"])["Value"].mean().unstack("Metric")

    cls = ["F1-macro", "F1-micro", "F1-rarity"]
    bio = [m for m in ["bNMI", "cLISI", "IsolatedLabelASW", "IsolatedLabelF1"]
           if m in piv.columns]

    out = {}
    for name, target, arm in PREDICTIONS:
        out[name] = {"target_datasets": target, "predicted_arm": arm, "metrics": {}}
        print(f"\n{'='*72}")
        print(f"{name}: does '{arm}' do relatively better on {target}?")
        print(f"{'='*72}")

        for mname, mets in [("Classification", cls), ("Bio-conservation", bio)]:
            g = gaps(piv, target, mets)
            rank = int(g.index.get_loc(arm)) + 1
            row = g.loc[arm]
            out[name]["metrics"][mname] = {
                "inside_pct_rank": round(float(row.inside), 4),
                "outside_pct_rank": round(float(row.outside), 4),
                "gap": round(float(row.gap), 4),
                "rank_of_gap_among_methods": rank,
                "n_methods": int(len(g)),
                "top5": [(m, round(float(v), 3)) for m, v in g["gap"].head(5).items()],
            }
            print(f"\n-- {mname} --")
            print(f"  {arm}")
            print(f"    percentile rank inside  {row.inside:.3f}")
            print(f"    percentile rank outside {row.outside:.3f}")
            print(f"    gap {row.gap:+.3f}  ->  rank {rank} of {len(g)} methods")
            print("  largest gaps overall:")
            for m, v in g["gap"].head(6).items():
                mark = "  <-- predicted" if m == arm else ""
                print(f"    {m:40s} {v:+.3f}{mark}")

    with open(HERE / "circularity_test.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE / 'circularity_test.json'}")


if __name__ == "__main__":
    main()
