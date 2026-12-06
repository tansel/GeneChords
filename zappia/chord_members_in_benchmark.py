"""How many of the lncRNA chord's members exist in the Zappia et al. benchmark?

The biotype coverage figures say what fraction of each GENCODE class the
benchmark's feature space holds. This asks the same question at the level of the
result: of the lncRNAs the bortezomib chord actually selects, how many were even
available to be selected there?

Run: /opt/anaconda3/envs/deepmapper/bin/python zappia/chord_members_in_benchmark.py
Out: zappia/chord_members_in_benchmark.json
"""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CHORD = HERE.parent / "results" / "tahoe" / "tahoe_chord_noncoding_CVCL_0546.json"
DATASETS = ["scIBPancreas", "neurips", "HLCAImmune"]


def main():
    d = json.loads(CHORD.read_text())
    members = sorted({g for seed in d["chord_top15_per_seed"] for g in seed})
    best_single = d["best_single_gene_per_seed"][0]

    uni = {}
    for ds in DATASETS:
        f = pd.read_csv(HERE / f"features-{ds}.tsv", sep="\t")
        uni[ds] = set(f.loc[f["all"].astype(bool), "Feature"])

    print(f"chord: {d['drug']} on {d['cell_name']}, "
          f"AUC {d['held_out_chord_auc']['mean']:.4f} against "
          f"{d['held_out_best_single_auc']['mean']:.4f} for {best_single} alone")
    print(f"{len(members)} distinct members across {len(d['seeds'])} seeds\n")

    print(f"{'member':22s} " + " ".join(f"{k:>14s}" for k in DATASETS))
    for g in members:
        marks = " ".join(f"{('present' if g in uni[k] else 'ABSENT'):>14s}"
                         for k in DATASETS)
        print(f"{g:22s} {marks}")

    out = {
        "chord": f"{d['drug']} / {d['cell_name']}",
        "chord_auc": d["held_out_chord_auc"]["mean"],
        "best_single_gene": best_single,
        "best_single_auc": d["held_out_best_single_auc"]["mean"],
        "n_members": len(members),
        "members": members,
        "present": {},
    }
    print()
    for k in DATASETS:
        n = sum(g in uni[k] for g in members)
        out["present"][k] = {"n": n, "of": len(members),
                             "pct": round(100 * n / len(members))}
        print(f"{k:14s}: {n}/{len(members)} present ({100*n/len(members):.0f}%)")

    (HERE / "chord_members_in_benchmark.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE / 'chord_members_in_benchmark.json'}")


if __name__ == "__main__":
    main()
