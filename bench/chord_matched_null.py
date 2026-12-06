"""Table 6 bands read with pydeepmapper.chords, plus the abundance-matched null the original
script (bench/sign_effect_replication.py) lacked.

Same three datasets, same seed, same split rule and rank bands as sign_effect_replication.py,
so the unweighted, signed and fitted AUCs reproduce that record. Added: for each band, twenty
random and twenty abundance-matched gene sets of the same size, each read as a signed mean with
training-split directions. A band "passes" when its signed mean beats every matched draw.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/chord_matched_null.py
Out: results/attribution_de/chord_matched_null.json
Needs pydeepmapper >= 1.1.0 (the chords module).
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Dev/deepmapper"))
from pydeepmapper.chords import GeneChordDetector  # noqa: E402
import pydeepmapper  # noqa: E402

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
DATASETS = [("Zheng sorted", "cache/cd4_sanity_input.npz", None),
            ("Hao CITE-seq", "cache/hao_sanity_input.npz", "donor"),
            ("OneK1K", "cache/onek1k_sanity_input.npz", "donor")]


def main():
    res = {"pydeepmapper": pydeepmapper.__version__, "seed": 0, "n_null": 20, "n_bins": 20,
           "note": "ranks, directions, standardisation and fits from the training split only; "
                   "nulls are signed means of same-size gene sets with training-split directions",
           "datasets": []}
    for name, path, dk in DATASETS:
        z = np.load(path, allow_pickle=True)
        det = GeneChordDetector(seed=0, n_null=20, n_bins=20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = det.fit(z["X"], z["y"], z["genes"], groups=z[dk] if dk else None)
        print(f"\n{name}: {f.split_on}")
        print(f.summary())
        entry = {"dataset": name, "split": f.split_on, "n_train": f.n_train, "n_test": f.n_test,
                 "n_eligible": f.n_eligible, "bands": []}
        for c in f.chords:
            entry["bands"].append({
                "rank_band": f"{c.rank_band[0]}-{c.rank_band[1]}", "n": len(c.members),
                "minority_direction": round(c.p_minority, 3),
                "unweighted": round(c.auc_unweighted, 4), "signed": round(c.auc_signed, 4),
                "fitted": round(c.auc_fitted, 4), "sign_gain": round(c.sign_gain, 4),
                "max_member_auc": round(c.max_member_auc, 4),
                "null_random": {k: round(v, 4) for k, v in c.null_random.items()},
                "null_matched": {k: round(v, 4) for k, v in c.null_matched.items()},
                "passes_matched_null": c.passes})
        res["datasets"].append(entry)
    with open(f"{OUT}/chord_matched_null.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/chord_matched_null.json")


if __name__ == "__main__":
    main()
