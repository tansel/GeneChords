"""E7 of the micropeptides plan: do lncRNAs with translation evidence carry more
T-cell state information than matched lncRNAs without it?

For each SMART-seq2 cohort, two models are trained: a DeepMapper CNN (the
attribution_sanity.py training loop, unchanged) and an L2 logistic regression on
standard-scaled values. Each is trained to classify the major T-cell group (types with at
least 50 cells) from lncRNA features alone: genes matching the paper's lncRNA
pattern, detected in at least 1% of cells. On the held-out 30% of cells, a target
set of lncRNAs is permuted across cells inside the trained network and the drop in
macro one-vs-rest AUC is recorded (Methods 4.10 of the T-cell paper). Targets:
  peptide   lncRNAs with any TransCODE Phase 1 peptide tier
  riboseq   lncRNAs with any Phase 1 or Phase 2 ORF
Sets are compared at one fixed size K = 30 genes, because a target can be larger
than the pool it is matched from (198 of 330 features carry a Ribo-seq ORF in
NSCLC), and a smaller permuted set costs less for that reason alone. Per seed, 20
random K-gene subsets of the target are compared with 20 K-gene sets drawn from
lncRNAs without that evidence, each matched bin for bin to one target subset on
mean expression (twenty quantile bins, the matched() rule of
group_permutation_matched.py). Three training seeds.

This is ablation by permutation rather than the retraining in the plan: one
trained network per seed, and every set permuted in it, as in the paper.
Attribution is never used.

Reading (PREREG amendment 3, corrected): for each model, the target carries more
state information if the median drop of its K-gene subsets exceeds the 95th
percentile of the matched null drops in at least two of the three seeds, in a
cohort.

Run (gpucampus1, A4000, from /media/tansel/PHEAVEN2/GeneChords):
  CUDA_VISIBLE_DEVICES=1 SANITY_DEVICE=cuda ~/miniconda3/envs/deepmapper/bin/python \
      bench/independent_validation/sorf_e7_ablation.py
Out: results/sorf/sorf_e7_ablation.json
"""
import gzip, json, os, sys, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, HERE)
import lncrna_replication_xcohort as x  # noqa: E402
from attribution_sanity import build_images, device_of, train  # noqa: E402
from sorf_e6_filtering import EV  # noqa: E402

R = f"{ROOT}/results/sorf"
SEEDS, N_NULL, N_REP, N_BINS, MIN_DET, K = [0, 1, 2], 20, 5, 20, 0.01, 30
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


class Linear:
    """L2 logistic regression with the same predict interface as the CNN arm."""
    def __init__(self, Xtr, ytr):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)

    def proba(self, Xflat, shape):
        return self.m.predict_proba(Xflat)


class CNN:
    def __init__(self, model):
        self.model = model

    def proba(self, Xflat, shape):
        self.model.eval()
        with torch.no_grad():
            return torch.softmax(self.model(Xflat.view(shape)), 1).cpu().numpy()


def macro_auc(model, Xflat, shape, y):
    return roc_auc_score(y, model.proba(Xflat, shape), multi_class="ovr", average="macro")


def shuffle_cols(Xflat, cols, rng):
    if isinstance(Xflat, torch.Tensor):
        for c in cols:
            Xflat[:, c] = Xflat[:, c][torch.randperm(Xflat.shape[0], device=Xflat.device)]
    else:
        for c in cols:
            Xflat[:, c] = Xflat[rng.permutation(Xflat.shape[0]), c]


def drop(model, Xflat, shape, y, cols, base, rng):
    if isinstance(Xflat, torch.Tensor):
        cols = torch.as_tensor(np.asarray(cols), dtype=torch.long, device=Xflat.device)
    ds = []
    for _ in range(N_REP):
        saved = Xflat[:, cols].clone() if isinstance(Xflat, torch.Tensor) else Xflat[:, cols].copy()
        shuffle_cols(Xflat, cols, rng)
        ds.append(base - macro_auc(model, Xflat, shape, y))
        Xflat[:, cols] = saved
    return float(np.mean(ds))


def bins_of(mean_expr):
    q = np.quantile(mean_expr, np.linspace(0, 1, N_BINS + 1)); q[-1] += 1e-9
    return np.digitize(mean_expr, q[1:-1])


def matched_to(subset, pool, bins, rng):
    """A set of len(subset) genes from pool, matched bin for bin; neighbouring bins
    are used when a bin runs short, and the set is never smaller than the subset."""
    out, used = [], set()
    for g in subset:
        for w in range(N_BINS):
            cand = [p for p in pool[np.abs(bins[pool] - bins[g]) <= w] if p not in used]
            if cand:
                pick = int(rng.choice(cand))
                out.append(pick); used.add(pick)
                break
    return np.array(out)


def flag(sym, key):
    r = EV.get(sym.upper())
    return bool(r) and r[key] == "1"


def run_cohort(c, dev):
    X, sym, typ = x.load(c)
    vc = {t: int((typ == t).sum()) for t in np.unique(typ)}
    types = sorted(t for t, n in vc.items() if n >= 50)
    keep = np.isin(typ, types)
    X, typ = X[keep], typ[keep]
    sym = np.asarray(sym).astype(str)
    lnc = np.array([bool(x.LNC.match(g)) for g in sym]) & ((X > 0).mean(0) >= MIN_DET)
    X, sym = X[:, lnc], sym[lnc]
    y = np.searchsorted(types, typ)
    nf = X.shape[1]
    me = X.mean(0)
    targets = {"peptide": np.array([flag(g, "peptide_any") for g in sym]),
               "riboseq": np.array([flag(g, "riboseq_any") for g in sym])}
    log(f"{c}: {len(y)} cells, types {types}, {nf} lncRNA features, "
        f"peptide {targets['peptide'].sum()}, riboseq {targets['riboseq'].sum()}")
    Xt, perm = build_images(X, 0, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
    bins = bins_of(me)
    out = {"n_cells": int(len(y)), "types": types, "n_features": int(nf), "k": K,
           "n_peptide": int(targets["peptide"].sum()), "n_riboseq": int(targets["riboseq"].sum()),
           "seeds": {}}
    for s in SEEDS:
        g = torch.Generator().manual_seed(s)
        order = torch.randperm(len(y), generator=g)
        n_te = int(0.3 * len(y))
        te, tr = order[:n_te], order[n_te:]
        yv = y[te.numpy()]
        cnn = CNN(train(Xt, yt, tr, len(types), nf, s, dev))
        lin = Linear(X[tr.numpy()], y[tr.numpy()])
        arms = {"cnn": (cnn, Xt[te].reshape(n_te, -1).clone().to(dev), (n_te,) + tuple(Xt.shape[1:]), inv),
                "linear": (lin, X[te.numpy()].copy(), None, np.arange(nf))}
        res = {}
        for arm, (model, Xf, shape, colmap) in arms.items():
            base = macro_auc(model, Xf, shape, yv)
            res[arm] = {"heldout_macro_auc": round(base, 4)}
            for name, tm in targets.items():
                tgt, pool = np.where(tm)[0], np.where(~tm)[0]
                if len(tgt) < K or len(pool) < K:
                    res[arm][name] = {"skipped": f"target {len(tgt)} or pool {len(pool)} under K={K}"}
                    continue
                rng = np.random.default_rng(1000 * s + 7)
                td, nd = [], []
                for k in range(N_NULL):
                    sub = rng.choice(tgt, K, replace=False)
                    nul = matched_to(sub, pool, bins, rng)
                    td.append(drop(model, Xf, shape, yv, colmap[sub], base, rng))
                    nd.append(drop(model, Xf, shape, yv, colmap[nul], base, rng))
                td, nd = np.array(td), np.array(nd)
                p95 = float(np.quantile(nd, 0.95))
                res[arm][name] = {"target_median_drop": round(float(np.median(td)), 5),
                                  "null_mean_drop": round(float(nd.mean()), 5), "null_p95": round(p95, 5),
                                  "ratio": round(float(np.median(td) / nd.mean()), 3) if nd.mean() > 0 else None,
                                  "above_p95": bool(np.median(td) > p95)}
                log(f"   seed {s} {arm:<6} {name}: subset drop {np.median(td):.4f} vs null "
                    f"{nd.mean():.4f} (p95 {p95:.4f}), base AUC {base:.4f}")
        out["seeds"][str(s)] = res
    for arm in ("cnn", "linear"):
        for name in targets:
            hits = sum(out["seeds"][k][arm].get(name, {}).get("above_p95", False) for k in out["seeds"])
            out[f"{arm}_{name}_above_p95_in_seeds"] = hits
            out[f"{arm}_{name}_reading"] = ("carries more state information than matched lncRNAs"
                                            if hits >= 2 else "no more state information than matched lncRNAs")
    return out


def main():
    dev, _ = device_of()
    res = {"task": "E7 micropeptides: permutation ablation of lncRNAs with translation evidence",
           "prereg": "results/sorf/PREREG.md, amendment 3", "seeds": SEEDS, "n_null": N_NULL,
           "n_rep": N_REP, "device": str(dev), "cohorts": {}}
    for c in x.COHORTS:
        res["cohorts"][c] = run_cohort(c, dev)
        json.dump(res, open(f"{R}/sorf_e7_ablation.json", "w"), indent=1)
    log(f"wrote {R}/sorf_e7_ablation.json")


if __name__ == "__main__":
    main()
