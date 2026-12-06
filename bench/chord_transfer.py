"""Transfer test: a chord published from one dataset, scored on another with nothing fitted.

For each ordered pair of the three datasets (Zheng bead-sorted CD4+ memory against the rest;
Hao CITE-seq and OneK1K memory against naive), genes are ranked by Welch |t| on every cell of
the source, the three rank bands (201 to 400, 401 to 600, 601 to 800) are taken with their
source directions, and each band is read on the target as the mean of signed z-scores,
standardised within the target, exactly as score_chord in the chords module reads a published
list. Members whose symbol is absent from the target are dropped and counted. Alongside: the
unweighted mean on the target (better orientation), a logistic regression fitted on source
z-scores and applied to target z-scores (weights transferred instead of signs), and twenty
random and twenty abundance-matched sets drawn in the source with source directions and read
on the target the same signed way, from two pools (any eligible non-member; non-members
outside the top 200 by source |t|). The same is done for the 60-gene occlusion set of
Figure 3 and the 89 cytoplasmic ribosomal genes, with directions from each source.

Zheng against Hao is a transfer between independent label definitions (bead sort against
surface protein) and references (hg19 against GRCh38, matched on symbol). Hao and OneK1K share
a label definition, so those pairs test cohort and platform version only.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/chord_transfer.py
Out: results/attribution_de/chord_transfer.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Dev/deepmapper"))
from pydeepmapper.chords import welch_t, _auc, _auc_oriented  # noqa: E402
import pydeepmapper  # noqa: E402

OUT = "results/attribution_de/chord_transfer.json"
DATASETS = {"Zheng sorted": ("cache/cd4_sanity_input.npz", True),
            "Hao CITE-seq": ("cache/hao_sanity_input.npz", False),
            "OneK1K": ("cache/onek1k_sanity_input.npz", False)}
BANDS = ((201, 400), (401, 600), (601, 800))
N_NULL, N_BINS, DETECT, SEED = 20, 20, 0.05, 0


def load(name):
    path, flip = DATASETS[name]
    z = np.load(path, allow_pickle=True)
    X, y = z["X"], z["y"].astype(int)
    genes = np.array([str(g) for g in z["genes"]])
    labels = [str(l) for l in z["labels"]]
    if flip:                       # the Zheng cache codes Memory as 0
        y, labels = 1 - y, labels[::-1]
    assert labels[1].lower().startswith("mem"), labels
    return X, y, genes


class Source:
    def __init__(self, name):
        self.name = name
        self.X, self.y, self.genes = load(name)
        self.mean = self.X.mean(0, dtype=np.float64)
        self.eligible = np.where((self.X > 0).mean(0) >= DETECT)[0]
        self.t = welch_t(self.X, self.y)
        self.order = self.eligible[np.argsort(-np.abs(self.t[self.eligible]), kind="stable")]
        q = np.quantile(self.mean[self.eligible], np.linspace(0, 1, N_BINS + 1)); q[-1] += 1e-9
        self.bins = np.digitize(self.mean, q[1:-1])

    def signs(self, cols):
        d = np.sign(self.t[cols]); d[d == 0] = 1
        return d

    def pool(self, cols, exclude_top):
        mask = np.zeros(self.X.shape[1], bool); mask[cols] = True
        p = self.eligible[~mask[self.eligible]]
        if exclude_top:
            p = np.setdiff1d(p, self.order[:exclude_top])
        return p

    def matched_draw(self, cols, pool, rng):
        need = np.bincount(self.bins[cols], minlength=N_BINS)
        mc = []
        for b, n_b in enumerate(need):
            if not n_b:
                continue
            cand = pool[self.bins[pool] == b]
            take = min(n_b, len(cand))
            if take:
                mc.extend(rng.choice(cand, take, replace=False).tolist())
            if n_b - take:
                rest = np.setdiff1d(pool, np.asarray(mc, dtype=int))
                order = np.argsort(np.abs(self.bins[rest] - b), kind="stable")
                mc.extend(rest[order[:n_b - take]].tolist())
        return np.asarray(mc)


def zscore_within(X, cols):
    sub = np.asarray(X[:, cols], dtype=np.float64)
    sd = sub.std(0); sd[sd == 0] = 1.0
    return (sub - sub.mean(0)) / sd


def read(src: Source, tgt: Source, cols, d, with_fit=True):
    """Read a source gene set (source columns, source signs) on the target."""
    index = {g: i for i, g in enumerate(tgt.genes)}
    keep = [(c, index[g], s) for c, g, s in zip(cols, src.genes[cols], d) if g in index]
    if len(keep) < 2:
        return None
    cs = np.array([k[0] for k in keep]); ct = np.array([k[1] for k in keep]); ds = np.array([k[2] for k in keep])
    Zt = zscore_within(tgt.X, ct)
    out = {"n_published": int(len(cols)), "n_present": int(len(keep)),
           "f_source": float(min((ds > 0).mean(), (ds < 0).mean())),
           "signed": _auc(tgt.y, (Zt * ds).mean(1)),
           "unweighted": _auc_oriented(tgt.y, Zt.mean(1))}
    tt = tgt.t[ct]
    out["sign_agreement_on_target"] = float((np.sign(tt) == ds).mean())
    dt = np.sign(tt); dt[dt == 0] = 1
    out["signed_with_target_directions_oracle"] = _auc(tgt.y, (Zt * dt).mean(1))
    if with_fit:
        from sklearn.linear_model import LogisticRegression
        Zs = zscore_within(src.X, cs)
        lr = LogisticRegression(max_iter=3000, C=1.0).fit(Zs, src.y)
        out["fitted_source_weights"] = _auc(tgt.y, lr.decision_function(Zt))
    return out


def signed_on_target(src, tgt, cols):
    r = read(src, tgt, cols, src.signs(cols), with_fit=False)
    return None if r is None else r["signed"]


def stats(v):
    v = [x for x in v if x is not None]
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def with_nulls(src, tgt, cols, d, rng):
    r = read(src, tgt, cols, d)
    if r is None:
        return None
    for pool_name, excl in (("all", 0), ("weak", 200)):
        pool = src.pool(cols, excl)
        rand = [signed_on_target(src, tgt, rng.choice(pool, len(cols), replace=False)) for _ in range(N_NULL)]
        matched = [signed_on_target(src, tgt, src.matched_draw(cols, pool, rng)) for _ in range(N_NULL)]
        r[f"null_random_{pool_name}"] = stats(rand)
        r[f"null_matched_{pool_name}"] = stats(matched)
        r[f"passes_matched_{pool_name}"] = bool(r["signed"] > r[f"null_matched_{pool_name}"]["max"] and r["signed"] > 0.5)
    for k, v in list(r.items()):
        if isinstance(v, float):
            r[k] = round(v, 4)
        elif isinstance(v, dict):
            r[k] = {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
    return r


def main():
    t0 = time.time()
    cyto = [l.strip() for l in open("data/rev1201/cyto_ribo_hgnc.txt") if l.strip() and not l.startswith("#")]
    occl = [str(g) for g in np.load("results/attribution_de/fig5_dense_panels.npz",
                                    allow_pickle=True)["occlusion__member_genes"]]
    srcs = {n: Source(n) for n in DATASETS}
    res = {"pydeepmapper": pydeepmapper.__version__, "bands": [f"{a}-{b}" for a, b in BANDS],
           "n_null": N_NULL, "n_bins": N_BINS, "detect_frac": DETECT, "seed": SEED,
           "reading": "genes ranked by Welch |t| on every source cell; source directions; on the target the "
                      "mean of signed z-scores standardised within the target, nothing fitted on the target; "
                      "nulls drawn in the source by source mean expression, source directions, read the same way; "
                      "fitted_source_weights is a logistic regression on source z-scores applied to target z-scores; "
                      "the oracle column uses target directions and is not a transfer",
           "datasets": {n: {"n_cells": int(len(s.y)), "n_memory": int(s.y.sum()), "n_genes": int(s.X.shape[1]),
                            "n_eligible": int(len(s.eligible))} for n, s in srcs.items()},
           "pairs": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sn, src in srcs.items():
            for tn, tgt in srcs.items():
                if sn == tn:
                    continue
                rng = np.random.default_rng(SEED + 1)
                shared = len(set(src.genes) & set(tgt.genes))
                pair = {"source": sn, "target": tn, "shared_symbols": shared, "bands": [], "named_sets": {}}
                for lo, hi in BANDS:
                    cols = src.order[lo - 1:hi]
                    r = with_nulls(src, tgt, cols, src.signs(cols), rng)
                    r["rank_band"] = f"{lo}-{hi}"
                    pair["bands"].append(r)
                index = {g: i for i, g in enumerate(src.genes)}
                for nm, syms in (("cytoplasmic_ribosomal_89", cyto), ("occlusion_60", occl)):
                    cols = np.array([index[g] for g in syms if g in index])
                    pair["named_sets"][nm] = with_nulls(src, tgt, cols, src.signs(cols), rng)
                    pair["named_sets"][nm]["n_in_source"] = int(len(cols))
                res["pairs"].append(pair)
                print(f"{sn} -> {tn}: " + " | ".join(
                    f"{b['rank_band']} present {b['n_present']} signed {b['signed']:.3f} unw {b['unweighted']:.3f} "
                    f"fit {b['fitted_source_weights']:.3f} agree {b['sign_agreement_on_target']:.2f} "
                    f"nullA {b['null_matched_all']['max']:.3f} nullW {b['null_matched_weak']['max']:.3f}"
                    for b in pair["bands"])
                    + f" || cyto {pair['named_sets']['cytoplasmic_ribosomal_89']['signed']:.3f}"
                    + f" occl {pair['named_sets']['occlusion_60']['signed']:.3f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print("wrote", OUT, res["seconds"], "s")


if __name__ == "__main__":
    main()
