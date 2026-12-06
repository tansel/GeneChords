"""Does the sign effect replicate outside the Zheng sorted data?

On sorted CD4 memory-versus-rest, reading a mixed-direction gene set as an
unweighted mean of z-scores sits at chance while applying each gene's direction
recovers about 0.38 AUC. One dataset and one contrast is not enough to build a
paper on, so this repeats it on CITE-seq (Hao, protein-gated labels, 8 donors) and
OneK1K (981 donors, split on donor so no cell from a scored donor is fitted on).

Same three readings throughout: unweighted mean of z-scores, signed mean using
directions taken from the training split only, and a fitted model.

Run: conda run -n deepmapper python bench/sign_effect_replication.py
Out: results/attribution_de/sign_effect_replication.json
"""
from __future__ import annotations
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
SEED = 0
DATASETS = [("Zheng sorted", "cache/cd4_sanity_input.npz", None),
            ("Hao CITE-seq", "cache/hao_sanity_input.npz", "donor"),
            ("OneK1K", "cache/onek1k_sanity_input.npz", "donor")]


def welch_t(X, y):
    A, B = X[y == 1], X[y == 0]
    se = np.sqrt(A.var(0, ddof=1)/len(A) + B.var(0, ddof=1)/len(B)); se[se == 0] = np.inf
    return (A.mean(0) - B.mean(0)) / se


def auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def main():
    res = {"note": "directions and gene ranking taken from the training split only",
           "datasets": []}
    for name, path, dkey in DATASETS:
        z = np.load(path, allow_pickle=True)
        X, y = z["X"], z["y"].astype(int)
        donor = z[dkey] if dkey and dkey in z else None
        rng = np.random.default_rng(SEED)
        if donor is None:
            idx = rng.permutation(len(y)); cut = int(0.6*len(y))
            tr, te = np.sort(idx[:cut]), np.sort(idx[cut:]); how = "cells"
        else:
            uds = np.array(sorted(set(donor))); rng.shuffle(uds)
            ted = set(uds[:max(1, int(round(0.4*len(uds))))].tolist())
            m = np.array([d in ted for d in donor])
            tr, te = np.where(~m)[0], np.where(m)[0]
            how = f"donor ({len(uds)} donors)"
        det = (X[tr] > 0).mean(0) >= 0.05
        elig = np.where(det)[0]
        t = welch_t(X[tr], y[tr])
        order = elig[np.argsort(-np.abs(t)[elig])]
        print(f"\n{name}: {len(y)} cells, {len(elig)} genes, split on {how}", flush=True)
        print(f"  {'rank band':16s} {'minority dir':>12s} {'unweighted':>11s} "
              f"{'signed':>8s} {'fitted':>8s} {'sign gain':>10s}")
        entry = {"dataset": name, "split": how, "n_cells": int(len(y)), "bands": []}
        for b in range(1, 4):                      # bands 201-400, 401-600, 601-800
            cols = order[b*200:(b+1)*200]
            if len(cols) < 200: break
            d = np.sign(t[cols]); d[d == 0] = 1
            minority = float(min((d > 0).mean(), (d < 0).mean()))
            mu, sd = X[tr][:, cols].mean(0), X[tr][:, cols].std(0)
            sd = np.where(sd == 0, 1, sd)
            Zte = (X[te][:, cols] - mu) / sd
            u = auc(y[te], Zte.mean(1))
            s_ = auc(y[te], (Zte * d).mean(1))
            mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
            mdl.fit(X[tr][:, cols], y[tr])
            f = float(roc_auc_score(y[te], mdl.predict_proba(X[te][:, cols])[:, 1]))
            band = f"{b*200+1}-{(b+1)*200}"
            entry["bands"].append({"rank_band": band, "minority_direction": round(minority, 3),
                                   "unweighted": round(u, 4), "signed": round(s_, 4),
                                   "fitted": round(f, 4),
                                   "sign_gain": round(s_ - u, 4),
                                   "fitting_gain_over_signed": round(f - s_, 4)})
            print(f"  {band:16s} {minority:12.3f} {u:11.4f} {s_:8.4f} {f:8.4f} "
                  f"{s_-u:+10.4f}", flush=True)
        res["datasets"].append(entry)
    gains = [b["sign_gain"] for d in res["datasets"] for b in d["bands"]]
    fits = [b["fitting_gain_over_signed"] for d in res["datasets"] for b in d["bands"]]
    res["summary"] = {"sign_gain_mean": round(float(np.mean(gains)), 4),
                      "sign_gain_min": round(float(np.min(gains)), 4),
                      "fitting_gain_mean": round(float(np.mean(fits)), 4),
                      "fitting_gain_max": round(float(np.max(fits)), 4)}
    print(f"\nsign gain across all bands and datasets: mean {np.mean(gains):+.4f}, "
          f"min {np.min(gains):+.4f}")
    print(f"fitting gain over signed: mean {np.mean(fits):+.4f}, max {np.max(fits):+.4f}")
    with open(f"{OUT}/sign_effect_replication.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}/sign_effect_replication.json")


if __name__ == "__main__":
    main()
