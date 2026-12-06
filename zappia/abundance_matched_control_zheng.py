"""Abundance-matched null for the cytoplasmic ribosomal set on the bead-sorted data.

Table 1's matched row said "not run" for the Zheng column. This fills it with the same design
as zappia/abundance_matched_control.py on the CITE-seq data: null sets of the ribosomal set's
size drawn gene by gene from the same bins of mean expression, each scored by the Table 1
classifier (L2 logistic regression, five stratified folds over cells, memory against the other
three sorted CD4+ populations). Each population is its own library, so this is a cell split.

Run: RIBO_SET=cyto /opt/anaconda3/envs/deepmapper/bin/python zappia/abundance_matched_control_zheng.py
Out: zappia/abundance_matched_control_zheng{suffix}.json
"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / ".." / "bench"))
os.environ.setdefault("RIBO_SET", "cyto")
from zheng_sorted_test import load, score, CONTRASTS, N_SPLITS, SEED  # noqa: E402
from abundance_matched_control import N_BINS, N_SEEDS  # noqa: E402
from ribo_sets import ribo_mask, ribo_report, suffix  # noqa: E402


def main():
    X, genes, labels = load()
    pos, neg = CONTRASTS["memory_vs_rest"]
    keep = np.isin(labels, pos + neg)
    Xc, y = X[keep], np.isin(labels[keep], pos).astype(int)
    is_rp = ribo_mask(genes); n_rp = int(is_rp.sum())
    mean_expr = Xc.mean(axis=0); detected = mean_expr > 0
    print(f"{Xc.shape[0]:,} cells, {Xc.shape[1]:,} genes, {n_rp} ribosomal, {int(detected.sum()):,} detected")
    q = np.quantile(mean_expr[detected], np.linspace(0, 1, N_BINS + 1)); q[-1] += 1e-9
    bins = np.digitize(mean_expr, q[1:-1])
    per_bin = np.bincount(bins[is_rp], minlength=N_BINS)
    rp_auc = score(Xc, y, lambda Xf, i: is_rp, n_rp)["auc"]
    print(f"ribosomal set AUC {rp_auc:.4f}")
    rng = np.random.default_rng(SEED)
    pool = np.where(detected & ~is_rp)[0]
    uniform, matched = [], []
    for s in range(N_SEEDS):
        m = np.zeros(len(genes), bool); m[rng.choice(pool, n_rp, replace=False)] = True
        uniform.append(score(Xc, y, lambda Xf, i, m=m: m, n_rp)["auc"])
        m = np.zeros(len(genes), bool)
        for b, k in enumerate(per_bin):
            if not k:
                continue
            cand = np.where(detected & ~is_rp & (bins == b))[0]
            m[rng.choice(cand, min(k, len(cand)), replace=False)] = True
        matched.append(score(Xc, y, lambda Xf, i, m=m: m, n_rp)["auc"])
        print(f"  draw {s+1:2d}: uniform {uniform[-1]:.4f}   matched {matched[-1]:.4f}", flush=True)
    out = {"data": "Zheng et al. 2017 bead-sorted CD4 populations, memory against helper, naive and regulatory",
           "n_cells": int(Xc.shape[0]), "n_ribosomal": n_rp, "ribo": ribo_report(genes),
           "splits": f"StratifiedKFold({N_SPLITS}) on cells; each population is its own library",
           "n_bins": N_BINS, "n_seeds": N_SEEDS,
           "ribosomal_auc": round(rp_auc, 4),
           "uniform_null": {"mean": round(float(np.mean(uniform)), 4), "values": uniform},
           "abundance_matched_null": {"mean": round(float(np.mean(matched)), 4),
                                      "min": round(min(matched), 4), "max": round(max(matched), 4),
                                      "values": matched},
           "advantage_over_matched": round(rp_auc - float(np.mean(matched)), 4)}
    path = HERE / f"abundance_matched_control_zheng{suffix()}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"matched null mean {np.mean(matched):.4f} ({min(matched):.4f} to {max(matched):.4f}); "
          f"advantage {out['advantage_over_matched']:+.4f}\nwrote {path}")


if __name__ == "__main__":
    main()
