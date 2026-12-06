"""Table 6 and Table S14 repeated over ten splits, with two null pools, plus the signed reading
of the gene sets the paper calls chords elsewhere.

For each dataset and each of ten seeds the split is redrawn (over cells for Zheng, over donors
for Hao and OneK1K), genes are ranked by Welch |t| on the training split, and the three rank
bands are read as in Table 6: unweighted mean of z-scores, signed mean with training-split
directions, logistic regression on the members. Each band is compared with twenty random and
twenty abundance-matched sets read the same signed way, drawn from two pools: every eligible
non-member ("all", the Table S14 null, which can hold markers) and the eligible genes outside
the top 200 by |t| ("weak", genes as weak as the bands). On the "all" pool the seed-0 values
reproduce results/attribution_de/chord_matched_null.json.

The named sets are read with test_set on the same splits: the 60 genes chosen by occlusion
attribution for Figure 4 (Zheng only) and the 89 HGNC cytoplasmic ribosomal genes (all three
datasets). Directions come from the training split, so this is the signed reading the paper
defines, applied to sets it did not define that way.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/chord_splits.py
Out: results/attribution_de/chord_splits.json
Needs pydeepmapper >= 1.1.1 (null_exclude_top).
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Dev/deepmapper"))
from pydeepmapper.chords import GeneChordDetector, split_by_group  # noqa: E402
import pydeepmapper  # noqa: E402

OUT = "results/attribution_de"
SEEDS = list(range(10))
POOLS = (("all", 0), ("weak", 200))
DATASETS = [("Zheng sorted", "cache/cd4_sanity_input.npz", None),
            ("Hao CITE-seq", "cache/hao_sanity_input.npz", "donor"),
            ("OneK1K", "cache/onek1k_sanity_input.npz", "donor")]


def band(c):
    return {"rank_band": None if c.rank_band is None else f"{c.rank_band[0]}-{c.rank_band[1]}",
            "n": len(c.members), "minority_fraction": round(c.p_minority, 4),
            "unweighted": round(c.auc_unweighted, 4), "signed": round(c.auc_signed, 4),
            "fitted": round(c.auc_fitted, 4), "sign_gain": round(c.sign_gain, 4),
            "fitting_gain": round(c.fitting_gain, 4), "max_member_auc": round(c.max_member_auc, 4),
            "null_random": {k: round(v, 4) for k, v in c.null_random.items()},
            "null_matched": {k: round(v, 4) for k, v in c.null_matched.items()},
            "passes_matched_null": bool(c.passes)}


def main():
    cyto = [l.strip() for l in open("data/rev1201/cyto_ribo_hgnc.txt") if l.strip() and not l.startswith("#")]
    occl = [str(g) for g in np.load("results/attribution_de/fig5_dense_panels.npz",
                                    allow_pickle=True)["occlusion__member_genes"]]
    res = {"pydeepmapper": pydeepmapper.__version__, "seeds": SEEDS, "n_null": 20, "n_bins": 20,
           "null_pools": {"all": "every eligible non-member gene",
                          "weak": "eligible non-members outside the top 200 by training-split |t|"},
           "named_sets": {"occlusion_60": {"n": len(occl), "source": "fig5_dense_panels.npz occlusion__member_genes"},
                          "cytoplasmic_ribosomal_89": {"n": len(cyto), "source": "data/rev1201/cyto_ribo_hgnc.txt"}},
           "note": "ranks, directions, standardisation and fits from the training split only; "
                   "nulls are signed means of same-size sets with training-split directions",
           "datasets": []}
    for name, path, dk in DATASETS:
        t0 = time.time()
        z = np.load(path, allow_pickle=True)
        X, y, genes = z["X"], z["y"], z["genes"]
        groups = z[dk] if dk else None
        entry = {"dataset": name, "n_cells": int(len(y)), "splits": []}
        for s in SEEDS:
            tr, te, how = split_by_group(y, groups, 0.4, s)
            rec = {"seed": s, "split_on": how, "n_train": int(len(tr)), "n_test": int(len(te))}
            if groups is not None:
                rec["groups_train"] = int(len(np.unique(groups[tr])))
                rec["groups_test"] = int(len(np.unique(groups[te])))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for pool, excl in POOLS:
                    det = GeneChordDetector(seed=s, n_null=20, n_bins=20, null_exclude_top=excl)
                    f = det.fit(X, y, genes, groups=groups)
                    rec[f"bands_null_{pool}"] = [band(c) for c in f.chords]
                det = GeneChordDetector(seed=s, n_null=20, n_bins=20)
                named = {"cytoplasmic_ribosomal_89": band(det.test_set(X, y, genes, cyto, groups=groups))}
                if name.startswith("Zheng"):
                    named["occlusion_60"] = band(det.test_set(X, y, genes, occl, groups=groups))
                rec["named_sets"] = named
            entry["splits"].append(rec)
            b = rec["bands_null_all"]
            print(f"{name} seed {s} {how}: signed " + " ".join(f"{x['signed']:.3f}" for x in b)
                  + " | matched max all " + " ".join(f"{x['null_matched']['max']:.3f}" for x in b)
                  + " | weak " + " ".join(f"{x['null_matched']['max']:.3f}" for x in rec["bands_null_weak"])
                  + f" | cyto signed {named['cytoplasmic_ribosomal_89']['signed']:.3f}", flush=True)
        entry["seconds"] = round(time.time() - t0, 1)
        res["datasets"].append(entry)
    with open(f"{OUT}/chord_splits.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}/chord_splits.json")


if __name__ == "__main__":
    main()
