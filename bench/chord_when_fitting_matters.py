"""When does fitting weights beat simply averaging the genes?

The paper predicts the answer at Section 2.6: "rising and falling members cancel,
and it is that cancellation, not the presence of both directions, that hides the
signal from an unsigned score." That is a boundary condition, and it has never been
tested directly. It also explains a result that otherwise looks like a refutation:
the eight canonical exhaustion markers all rise in tumour-infiltrating cells, so
they are direction-aligned, and there an unweighted mean beat the fitted model.

This measures the prediction. For gene sets of varying direction mixture, compare a
fitted signed combination against the unweighted mean of z-scores, the way a panel
is normally read. Both are scored on cells that took no part in ranking or fitting.
Direction mixture is the fraction of members moving against the majority, measured
on the training split only.

Run: conda run -n deepmapper python bench/chord_when_fitting_matters.py
Out: results/attribution_de/chord_when_fitting_matters.json
"""
from __future__ import annotations
import json, os, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
SEED = 0


def welch_t(X, y):
    A, B = X[y == 1], X[y == 0]
    se = np.sqrt(A.var(0, ddof=1)/len(A) + B.var(0, ddof=1)/len(B)); se[se == 0] = np.inf
    return (A.mean(0) - B.mean(0)) / se


def auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def fitted(Xtr, ytr, Xte, yte, cols):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    m.fit(Xtr[:, cols], ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte[:, cols])[:, 1]))


def unweighted(Xtr, Xte, yte, cols):
    mu, sd = Xtr[:, cols].mean(0), Xtr[:, cols].std(0)
    sd = np.where(sd == 0, 1, sd)
    return auc(yte, ((Xte[:, cols] - mu) / sd).mean(1))


def signed_mean(Xtr, ytr, Xte, yte, cols):
    """Unweighted but direction-aware: the fix a practitioner would reach for."""
    mu, sd = Xtr[:, cols].mean(0), Xtr[:, cols].std(0)
    sd = np.where(sd == 0, 1, sd)
    d = np.sign(welch_t(Xtr, ytr)[cols]); d[d == 0] = 1
    return auc(yte, (((Xte[:, cols] - mu) / sd) * d).mean(1))


def main():
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(int), np.array([str(g) for g in z["genes"]])
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(y)); cut = int(0.6*len(y))
    tr, te = np.sort(idx[:cut]), np.sort(idx[cut:])
    det = (X[tr] > 0).mean(0) >= 0.05
    elig = np.where(det)[0]
    t = welch_t(X[tr], y[tr])
    order = elig[np.argsort(-np.abs(t)[elig])]

    sets = [(f"rank {b*200+1}-{(b+1)*200}", order[b*200:(b+1)*200]) for b in range(5)]
    ribo = np.where(np.array([bool(RIBO.match(g)) for g in genes]) & det)[0]
    sets.append(("ribosomal set", ribo))

    print(f"{'gene set':22s} {'n':>5s} {'minority dir':>13s} {'unweighted':>11s} "
          f"{'signed mean':>12s} {'fitted':>8s} {'fitted gain':>12s}")
    res = {"n_train": int(len(tr)), "n_scored": int(len(te)), "sets": []}
    for name, cols in sets:
        if len(cols) < 20: continue
        d = np.sign(t[cols]); d[d == 0] = 1
        minority = float(min((d > 0).mean(), (d < 0).mean()))
        u = unweighted(X[tr], X[te], y[te], cols)
        sm = signed_mean(X[tr], y[tr], X[te], y[te], cols)
        f = fitted(X[tr], y[tr], X[te], y[te], cols)
        res["sets"].append({"set": name, "n_genes": int(len(cols)),
                            "minority_direction_fraction": round(minority, 3),
                            "unweighted_mean_z": round(u, 4),
                            "signed_mean_z": round(sm, 4),
                            "fitted": round(f, 4),
                            "fitted_minus_signed": round(f - sm, 4),
                            "fitted_minus_unweighted": round(f - u, 4)})
        print(f"{name:22s} {len(cols):5d} {minority:13.3f} {u:11.4f} {sm:12.4f} "
              f"{f:8.4f} {f-sm:+12.4f}", flush=True)
    with open(f"{OUT}/chord_when_fitting_matters.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/chord_when_fitting_matters.json")


if __name__ == "__main__":
    main()
