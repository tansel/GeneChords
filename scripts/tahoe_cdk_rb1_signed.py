"""C-B1 (CDK4/6 part): the RB1 panels with signed transfer, three reference fits.

tahoe_ribociclib_rb1.py and tahoe_cdk_rb1_param.py kept one reference fit (seed 0) and stored
every transfer AUC folded as max(a, 1 - a), which is what Table 5 reports. Table 4 (adagrasib)
reports the sign kept, so the two tables disagree on convention. This script reads the panel
and reference line from the existing record, reuses the cached cells, and for each of three
60/40 splits of the reference line fits the top-60 chord on the training 60% and applies it to
every other panel line with its sign kept: AUC of the decision function with the drug as the
positive class, below 0.5 meaning the chord reads backwards there. It also writes the folded
value, the chord read as a signed gene list (directions from the reference training split, z
within the target line, no weights) and a 200-draw cell bootstrap on the seed-0 transfer, so
the seed-0 folded value can be checked against the record it replaces.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_cdk_rb1_signed.py Ribociclib
     ~/miniconda3/envs/tahoe/bin/python tahoe_cdk_rb1_signed.py palbociclib
     ~/miniconda3/envs/tahoe/bin/python tahoe_cdk_rb1_signed.py Abemaciclib
Out: results/tahoe_<drug>_rb1_signed.json
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
DRUG = sys.argv[1] if len(sys.argv) > 1 else "Ribociclib"
RECORD = f"{OUTD}/results/tahoe_{DRUG.lower()}_rb1_panel.json"
OUT = f"{OUTD}/results/tahoe_{DRUG.lower()}_rb1_signed.json"
SEEDS, TOPK, N_BOOT = [0, 1, 2], 60, 200
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)


def cache_dir():
    # the ribociclib record came from tahoe_ribociclib_rb1.py (cache/ribociclib); the other two
    # from tahoe_cdk_rb1_param.py (cache/cdk_<drug>)
    for d in (f"{OUTD}/cache/{DRUG.lower()}", f"{OUTD}/cache/cdk_{DRUG.lower()}"):
        if os.path.exists(f"{d}/genes.npy"):
            return d
    raise SystemExit(f"no cache for {DRUG} under {OUTD}/cache")


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel(); counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X; Xn.data = np.log1p(Xn.data); return Xn.tocsc()


def balance_platewise(X, y, plates, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep)); return X[sel], y[sel]


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 2000):
        block = np.asarray(Xtr[:, lo:lo + 2000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 2000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def zscore(Xd):
    sd = Xd.std(0); sd[sd == 0] = 1.0; return (Xd - Xd.mean(0)) / sd


def signed_mean_auc(Xd, y, d):
    return float(roc_auc_score(y, (zscore(Xd) * d).mean(1)))


def main():
    rec = json.load(open(RECORD))
    panel = {cl: (v["name"], v["rb1"]) for cl, v in rec["panel"].items()}
    ref = next(cl for cl, (n, _) in panel.items() if n == rec["reference_line"])
    CDIR = cache_dir()
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    data = {}
    for cl in panel:
        if not os.path.exists(f"{CDIR}/{cl}_meta.npz"):
            log(f"skip {panel[cl][0]}: not cached"); continue
        z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
        if len(z["y"]) == 0 or z["y"].sum() == 0:
            log(f"skip {panel[cl][0]}: no drug cells"); continue
        Xb, yb = balance_platewise(normalize(sparse.load_npz(f"{CDIR}/{cl}_X.npz")), z["y"], z["plates"])
        data[cl] = (Xb.tocsc(), yb)
        log(f"{panel[cl][0]} ({panel[cl][1]}): balanced {len(yb)} cells")
    assert ref in data, "reference line not cached"
    Xr, yr = data[ref]
    others = [cl for cl in data if cl != ref]
    res = {"drug": DRUG, "control": rec["control"], "reference_line": panel[ref][0], "record_replaced": os.path.basename(RECORD),
           "panel": {panel[cl][0]: {"cellosaurus": cl, "rb1": panel[cl][1], "n_balanced": int(len(data[cl][1]))} for cl in data},
           "protocol": "reference balanced plate-wise (seed 0), 60/40 stratified split per seed, top-60 by folded "
                       "train AUC, L2 logistic regression on standardised members; transfer AUC is "
                       "roc_auc_score(drug=1, decision_function) on the whole balanced target line, not folded; "
                       "folded value kept beside it for the check against the record",
           "topK": TOPK, "seeds": SEEDS, "seeds_out": {}}
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=s)
        Xtr, Xte, ytr, yte = Xr[itr], Xr[ite], yr[itr], yr[ite]
        top = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
        Xtr_d = np.asarray(Xtr[:, top].todense()); Xte_d = np.asarray(Xte[:, top].todense())
        sc = StandardScaler().fit(Xtr_d)
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr_d), ytr)
        within = float(roc_auc_score(yte, clf.decision_function(sc.transform(Xte_d))))
        dirs = np.sign(Xtr_d[ytr == 1].mean(0) - Xtr_d[ytr == 0].mean(0)); dirs[dirs == 0] = 1
        lines = {}
        for cl in others:
            Xo, yo = data[cl]
            Xo_d = np.asarray(Xo[:, top].todense())
            dec = clf.decision_function(sc.transform(Xo_d))
            a = float(roc_auc_score(yo, dec))
            row = {"rb1": panel[cl][1], "transfer_auc_signed": round(a, 4), "transfer_auc_folded": round(max(a, 1 - a), 4),
                   "signed_mean_auc": round(signed_mean_auc(Xo_d, yo, dirs), 4)}
            if s == 0:
                rb = np.random.default_rng(7); bs = []; n = len(yo)
                for _ in range(N_BOOT):
                    ix = rb.integers(0, n, n)
                    if yo[ix].min() != yo[ix].max():
                        bs.append(roc_auc_score(yo[ix], dec[ix]))
                row["bootstrap_95"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
                row["record_folded"] = rec["lines"].get(panel[cl][0], {}).get("transfer_auc_from_ref")
            lines[panel[cl][0]] = row
            log(f"  seed {s} -> {panel[cl][0]} ({panel[cl][1]}): signed {a:.4f} folded {max(a,1-a):.4f}"
                + (f" record {row['record_folded']}" if s == 0 else ""))
        res["seeds_out"][f"seed_{s}"] = {"reference_within_auc": round(within, 4), "members": [str(genes[c]) for c in top],
                                         "coef": [round(float(w), 5) for w in clf.coef_[0]], "lines": lines}
        json.dump(res, open(OUT, "w"), indent=2)
    names = [panel[cl][0] for cl in others]
    mut = np.array([panel[cl][1] == "RB1-mut" for cl in others])
    t = np.array([np.mean([res["seeds_out"][f"seed_{s}"]["lines"][n]["transfer_auc_signed"] for s in SEEDS]) for n in names])
    res["summary"] = {"scored_lines": names, "rb1_mut": [bool(v) for v in mut],
                      "transfer_signed_mean_over_seeds": [round(float(v), 4) for v in t],
                      "mean_rb1_mut": round(float(t[mut].mean()), 4) if mut.any() else None,
                      "mean_rb1_wt": round(float(t[~mut].mean()), 4) if (~mut).any() else None,
                      "any_below_half": bool((t < 0.5).any())}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=2)
    log(f"{DRUG} SIGNED COMPLETE: RB1-mut mean {res['summary']['mean_rb1_mut']} wt mean {res['summary']['mean_rb1_wt']}, wrote {OUT}")


if __name__ == "__main__":
    main()
