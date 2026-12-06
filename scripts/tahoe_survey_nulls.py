"""C-C4 and C-C5: intervals, a permutation null and baselines for the SW480 survey.

Per drug, on the survey's own balanced contrast (cache/survey_sw480): ten 60/40 splits of the
chord, the best single gene and their gap; a label-permuted run of the full protocol at
seed 0; and, at seed 0, baselines that need no gene selection: library size (log total
counts), mitochondrial fraction, a two-feature logistic regression on both, sixty random
detected genes with fitted weights (mean of five draws), and a logistic regression on every
detected gene.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_survey_nulls.py
Out: results/tahoe_survey_nulls_SW480.csv, results/tahoe_survey_nulls_SW480.json
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import OUTD, TOPK, Chord, detected, log, normalize, single_auc  # noqa: E402

S = f"{OUTD}/cache/survey_sw480"
OUTC, OUTJ = f"{OUTD}/results/tahoe_survey_nulls_SW480.csv", f"{OUTD}/results/tahoe_survey_nulls_SW480.json"
N_SPLITS, N_RAND = 10, 5
genes = np.load(f"{S}/genes.npy", allow_pickle=True).astype(str)
z = np.load(f"{S}/meta.npz", allow_pickle=True); drug, plates = z["drug"].astype(str), z["plates"].astype(str)
Xraw = sparse.load_npz(f"{S}/X.npz").tocsr()
lib = np.asarray(Xraw.sum(axis=1)).ravel()
mt = np.array([g.startswith("MT-") for g in genes])
mito = np.asarray(Xraw[:, mt].sum(axis=1)).ravel() / np.maximum(lib, 1)
X = normalize(Xraw); del Xraw
ctrl = np.where(drug == "DMSO_TF")[0]
feat = detected(X[ctrl])
log(f"{len(ctrl)} vehicle cells, {len(feat)} features detected in >=1%")
rng = np.random.default_rng(0)
rows = []
dnames = sorted(set(drug) - {"DMSO_TF"})
for i, dr in enumerate(dnames):
    pos = np.where(drug == dr)[0]
    if len(pos) < 200:
        continue
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = ctrl[plates[ctrl] == p]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep)); yb = (drug[sel] == dr).astype(np.int8); Xb = X[sel]
    r = {"drug": dr, "n_balanced": int(len(yb))}
    ch_, sg_ = [], []
    for s in range(N_SPLITS):
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
        ch = Chord(Xb[itr], yb[itr], feat=feat)
        ch_.append(ch.auc(Xb[ite], yb[ite])); sg_.append(ch.single_auc_on(Xb[ite], yb[ite]))
        if s == 0:
            itr0, ite0 = itr, ite
    ch_, sg_ = np.array(ch_), np.array(sg_); gap = ch_ - sg_
    r.update({"chord_mean": ch_.mean(), "chord_sd": ch_.std(), "chord_min": ch_.min(), "chord_max": ch_.max(),
              "single_mean": sg_.mean(), "gap_mean": gap.mean(), "gap_sd": gap.std(), "gap_min": gap.min(),
              "gap_positive_splits": int((gap > 0).sum())})
    # label permutation: the full protocol on shuffled labels, seed-0 split
    yp = rng.permutation(yb)
    itr, ite = train_test_split(np.arange(len(yp)), test_size=0.4, stratify=yp, random_state=0)
    chp = Chord(Xb[itr], yp[itr], feat=feat)
    r["perm_chord_auc"] = chp.auc(Xb[ite], yp[ite]); r["perm_single_auc"] = chp.single_auc_on(Xb[ite], yp[ite])
    # baselines on the seed-0 split
    ytr, yte = yb[itr0], yb[ite0]
    r["libsize_auc"] = single_auc(lib[sel][ite0], yte); r["mito_auc"] = single_auc(mito[sel][ite0], yte)
    Q = np.c_[np.log1p(lib[sel]), mito[sel]]; sc = StandardScaler().fit(Q[itr0])
    r["lib_mito_lr_auc"] = roc_auc_score(yte, LogisticRegression(max_iter=1000).fit(sc.transform(Q[itr0]), ytr).decision_function(sc.transform(Q[ite0])))
    ra = []
    for k in range(N_RAND):
        cols = rng.choice(feat, TOPK, replace=False)
        A = np.asarray(Xb[itr0][:, cols].todense()); B = np.asarray(Xb[ite0][:, cols].todense())
        sc2 = StandardScaler().fit(A)
        ra.append(roc_auc_score(yte, LogisticRegression(max_iter=2000).fit(sc2.transform(A), ytr).decision_function(sc2.transform(B))))
    r["random60_lr_auc_mean"] = float(np.mean(ra))
    lr = LogisticRegression(max_iter=500, C=1.0).fit(Xb[itr0][:, feat], ytr)
    r["allgene_lr_auc"] = roc_auc_score(yte, lr.decision_function(Xb[ite0][:, feat]))
    rows.append({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    if i % 25 == 0:
        log(f"{i}/{len(dnames)} {dr}: chord {ch_.mean():.3f} +- {ch_.std():.3f}, gap {gap.mean():+.3f} ({int((gap>0).sum())}/10 positive), "
            f"perm {r['perm_chord_auc']:.3f}, lib {r['libsize_auc']:.3f}, mito {r['mito_auc']:.3f}, rand60 {r['random60_lr_auc_mean']:.3f}, all {r['allgene_lr_auc']:.3f}")
        pd.DataFrame(rows).to_csv(OUTC, index=False)
df = pd.DataFrame(rows); df.to_csv(OUTC, index=False)
summ = {"n_drugs": len(df), "splits": N_SPLITS,
        "chord_sd_median": float(df.chord_sd.median()), "gap_sd_median": float(df.gap_sd.median()),
        "share_gap_positive_all_splits": float((df.gap_positive_splits == N_SPLITS).mean()),
        "share_gap_positive_majority": float((df.gap_positive_splits >= 6).mean()),
        "share_gap_mean_positive": float((df.gap_mean > 0).mean()),
        "perm_chord_auc_median": float(df.perm_chord_auc.median()), "perm_chord_auc_q95": float(df.perm_chord_auc.quantile(.95)),
        "libsize_auc_median": float(df.libsize_auc.median()), "mito_auc_median": float(df.mito_auc.median()),
        "lib_mito_lr_auc_median": float(df.lib_mito_lr_auc.median()), "random60_lr_auc_median": float(df.random60_lr_auc_mean.median()),
        "allgene_lr_auc_median": float(df.allgene_lr_auc.median()), "chord_auc_median": float(df.chord_mean.median()),
        "share_chord_above_allgene": float((df.chord_mean > df.allgene_lr_auc).mean()),
        "share_chord_above_random60": float((df.chord_mean > df.random60_lr_auc_mean).mean()),
        "share_chord_above_lib_mito": float((df.chord_mean > df.lib_mito_lr_auc).mean())}
summ = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}
json.dump(summ, open(OUTJ, "w"), indent=2)
log(f"SURVEY NULLS COMPLETE: {summ}")
