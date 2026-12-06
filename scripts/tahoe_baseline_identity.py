"""Baseline (unperturbed) identity chords from Tahoe DMSO cells.

Uses only the DMSO rows already cached by the drug-panel runs: 14 lines
across Bowel, Pancreas, Lung, Bladder, CNS and Cervix. Three questions:

  A. line identity: one-vs-rest chord AUC per line (expected near 1; the
     Mosaic design pools all lines in shared wells, so this is not a batch
     artefact).
  B. organ identity with the LINE held out: train an organ-vs-rest chord
     with one line of that organ (and one non-organ line) excluded, then
     score the held-out lines. Only transfer to an unseen line shows the
     chord reads tissue, not line idiosyncrasy.
  C. lncRNA-only line chord for two same-organ lines (SW480 vs LoVo).

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_baseline_identity.py
Out: results/tahoe_baseline_identity.json
"""
from __future__ import annotations
import json, os, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
LINES = {  # cache path fragment -> (name, organ)
    "adagrasib/CVCL_0546": ("SW480", "Bowel"), "adagrasib/CVCL_0399": ("LoVo", "Bowel"),
    "adagrasib/CVCL_0428": ("MIA PaCa-2", "Pancreas"), "adagrasib/CVCL_0480": ("PANC-1", "Pancreas"),
    "adagrasib/CVCL_0334": ("Hs 766T", "Pancreas"),
    "adagrasib/CVCL_1285": ("HOP62", "Lung"), "adagrasib/CVCL_1517": ("NCI-H2030", "Lung"),
    "adagrasib/CVCL_1495": ("NCI-H1792", "Lung"), "adagrasib/CVCL_1547": ("NCI-H23", "Lung"),
    "adagrasib/CVCL_0459": ("NCI-H460", "Lung"), "adagrasib/CVCL_0023": ("A549", "Lung"),
    "ribociclib/CVCL_0359": ("J82", "Bladder"), "ribociclib/CVCL_0131": ("A-172", "CNS"),
    "ribociclib/CVCL_1094": ("C-33 A", "Cervix"),
}
CAP = 4000
TOPK = 60
SEEDS = [0, 1, 2]
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr, cols=None):
    idx = np.arange(Xtr.shape[1]) if cols is None else np.asarray(cols)
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(len(idx))
    for lo in range(0, len(idx), 3000):
        sel = idx[lo:lo + 3000]
        block = np.asarray(Xtr[:, sel].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def chord(Xtr, ytr, Xte, yte, cols=None, topk=TOPK):
    aucs = mass_auc(Xtr, ytr, cols)
    base = np.arange(Xtr.shape[1]) if cols is None else np.asarray(cols)
    order = base[np.argsort(aucs)[::-1][:topk]]
    Xtr_d, Xte_d = np.asarray(Xtr[:, order].todense()), np.asarray(Xte[:, order].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
    c = roc_auc_score(yte, clf.decision_function(Xte_d))
    bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(len(order))]))
    return c, single_auc(Xte_d[:, bi], yte), order


def main():
    rng = np.random.default_rng(0)
    genes = np.load(f"{OUTD}/cache/adagrasib/genes.npy", allow_pickle=True).astype(str)
    Xs, names, organs = [], [], []
    for frag, (name, organ) in LINES.items():
        z = np.load(f"{OUTD}/cache/{frag}_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{OUTD}/cache/{frag}_X.npz")
        rows = np.where(z["y"] == 0)[0]
        if len(rows) > CAP:
            rows = rng.choice(rows, CAP, replace=False)
        Xs.append(X[rows]); names += [name] * len(rows); organs += [organ] * len(rows)
        log(f"{name} ({organ}): {len(rows)} DMSO cells")
    X = normalize(sparse.vstack(Xs).tocsr())
    names = np.array(names); organs = np.array(organs)
    res = {"n_cells": int(X.shape[0]), "lines": sorted(set(names.tolist())), "topK": TOPK,
           "protocol": "DMSO cells only; selection on TRAIN only", "line_identity": {},
           "organ_heldout_line": {}, "lncRNA_line": {}}

    # A. line identity, one-vs-rest, three example lines + summary over all
    all_line = {}
    for ln in sorted(set(names.tolist())):
        y = (names == ln).astype(np.int8)
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=0)
        c, s, order = chord(X[itr], y[itr], X[ite], y[ite])
        all_line[ln] = {"chord_auc": round(float(c), 4), "best_single_auc": round(float(s), 4)}
        log(f"A {ln}: chord {c:.4f} single {s:.4f}")
    res["line_identity"] = all_line

    # B. organ chord with held-out line
    for organ, test_line in [("Lung", "NCI-H460"), ("Pancreas", "PANC-1"), ("Bowel", "LoVo")]:
        held_neg = "C-33 A" if organ != "Cervix" else "J82"
        tr_mask = (names != test_line) & (names != held_neg)
        te_mask = (names == test_line) | (names == held_neg)
        ytr = (organs[tr_mask] == organ).astype(np.int8)
        yte = (organs[te_mask] == organ).astype(np.int8)
        aucs = mass_auc(X[np.where(tr_mask)[0]], ytr)
        order = np.argsort(aucs)[::-1][:TOPK]
        Xtr_d = np.asarray(X[np.where(tr_mask)[0]][:, order].todense())
        Xte_d = np.asarray(X[np.where(te_mask)[0]][:, order].todense())
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
        c = roc_auc_score(yte, clf.decision_function(Xte_d))
        res["organ_heldout_line"][organ] = {
            "held_out_line": test_line, "held_out_nonorgan": held_neg,
            "auc_on_unseen_lines": round(float(c), 4),
            "chord_top10": [str(genes[j]) for j in order[:10]]}
        log(f"B {organ} (test {test_line} vs {held_neg}): AUC {c:.4f}")

    # C. lncRNA-only chord separating two same-organ lines
    lnc = set(json.load(open(f"{OUTD}/annot/gencode_lncRNA_symbols.json")))
    pair = (names == "SW480") | (names == "LoVo")
    Xp, yp = X[np.where(pair)[0]], (names[pair] == "SW480").astype(np.int8)
    det = np.asarray((Xp > 0).mean(axis=0)).ravel()
    feat = np.where(np.array([g in lnc for g in genes]) & (det >= 0.05))[0]
    itr, ite = train_test_split(np.arange(len(yp)), test_size=0.4, stratify=yp, random_state=0)
    c, s, order = chord(Xp[itr], yp[itr], Xp[ite], yp[ite], cols=feat, topk=min(TOPK, len(feat)))
    res["lncRNA_line"] = {"contrast": "SW480 vs LoVo (both Bowel)",
                          "n_lncRNA_features": int(len(feat)),
                          "chord_auc": round(float(c), 4), "best_single_auc": round(float(s), 4),
                          "chord_top10": [str(genes[j]) for j in order[:10]]}
    log(f"C SW480-vs-LoVo lncRNA-only: chord {c:.4f} single {s:.4f} ({len(feat)} lncRNAs)")
    json.dump(res, open(f"{OUTD}/results/tahoe_baseline_identity.json", "w"), indent=2)
    log("BASELINE IDENTITY COMPLETE")


if __name__ == "__main__":
    main()
