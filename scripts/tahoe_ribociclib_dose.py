"""Dose-stratified Ribociclib chord vs RB1 status.

The pooled panel failed to separate RB1-mutant from wild-type lines, and its
chord looked like generic stress, consistent with off-target CDK activity at
high dose. Tahoe doses Ribociclib at 0.05, 0.5 and 5.0 uM; 50 nM is
CDK4/6-selective. This run stratifies by dose: per line and dose, a
plate-balanced chord vs DMSO (train-split selection, three seeds), the
fraction of the chord that is canonical E2F-target genes, and a fixed-chord
transfer from the reference wild-type line fitted at the same dose.

Drug cells are re-extracted with the sample field (which carries the dose);
DMSO controls are reused from the pooled run's caches. Fully offline.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_ribociclib_dose.py
Out: results/tahoe_ribociclib_dose_panel.json
"""
from __future__ import annotations
import json, os, time
import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import pyarrow.compute as pc
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CDIR = f"{OUTD}/cache/ribociclib"
DDIR = f"{OUTD}/cache/ribociclib_dose"
DRUG, CTRL = "Ribociclib", "DMSO_TF"
PANEL = {"CVCL_0359": ("J82", "RB1-mut"), "CVCL_0131": ("A-172", "RB1-mut"),
         "CVCL_1094": ("C-33 A", "RB1-mut"), "CVCL_0546": ("SW480", "RB1-wt"),
         "CVCL_0459": ("NCI-H460", "RB1-wt"), "CVCL_0480": ("PANC-1", "RB1-wt")}
REF = "CVCL_0546"
SEEDS = [0, 1, 2]
TOPK = 60
E2F = {"E2F1", "E2F2", "CCNE1", "CCNE2", "CCNA2", "CDK1", "CDC6", "CDC45", "CDT1",
       "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "PCNA", "RRM1", "RRM2",
       "TYMS", "TK1", "DHFR", "POLA1", "POLE", "GINS1", "GINS2", "ORC1", "ORC6",
       "CHEK1", "PLK1", "BUB1", "CCNB1", "AURKA", "AURKB", "FOXM1", "MYBL2",
       "CDC20", "MKI67", "TOP2A"}
os.makedirs(DDIR, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def sample_dose_map():
    sm = pd.read_parquet(f"{ROOT}/metadata/sample_metadata.parquet")
    r = sm[sm.drug == DRUG]
    out = {}
    for _, row in r.iterrows():
        conc = eval(row.drugname_drugconc)[0][1] if isinstance(row.drugname_drugconc, str) \
            else row.drugname_drugconc[0][1]
        out[row["sample"]] = float(conc)
    log(f"dose map: {out}")
    return out


def extract_drug():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id").isin(list(PANEL)) & (pc.field("drug") == DRUG)
    store = {cl: ([], [], [], [], []) for cl in PANEL}   # ri, rj, rv, samples, plates
    ncell = {cl: 0 for cl in PANEL}
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "sample",
                                                     "plate", "cell_line_id"], filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, smp, p, cl in zip(batch.column("genes").to_pylist(),
                                    batch.column("expressions").to_pylist(),
                                    batch.column("sample").to_pylist(),
                                    batch.column("plate").to_pylist(),
                                    batch.column("cell_line_id").to_pylist()):
            ri, rj, rv, samples, plates = store[cl]
            n = ncell[cl]
            cc = [tok2col[t] for t in g if t in tok2col]
            ri.extend([n] * len(cc)); rj.extend(cc)
            rv.extend([v for t, v in zip(g, e) if t in tok2col])
            samples.append(smp); plates.append(p); ncell[cl] = n + 1
        if bi % 4000 == 0:
            log(f"batch {bi}: {sum(ncell.values())} drug cells")
    n_genes = len(gm)
    for cl, (ri, rj, rv, samples, plates) in store.items():
        X = sparse.csr_matrix((rv, (ri, rj)), shape=(ncell[cl], n_genes), dtype=np.float32)
        sparse.save_npz(f"{DDIR}/{cl}_X.npz", X)
        np.savez(f"{DDIR}/{cl}_meta.npz", samples=np.array(samples), plates=np.array(plates))
        log(f"cached {PANEL[cl][0]}: {ncell[cl]} drug cells")


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsc()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 2000):
        block = np.asarray(Xtr[:, lo:lo + 2000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 2000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def main():
    doses = sample_dose_map()
    if not os.path.exists(f"{DDIR}/{REF}_meta.npz"):
        extract_drug()
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True)
    res = {"dataset": "Tahoe-100M (local copy)", "drug": DRUG, "control": CTRL,
           "panel": {cl: {"name": n, "rb1": s} for cl, (n, s) in PANEL.items()},
           "reference_line": PANEL[REF][0], "topK": TOPK, "seeds": SEEDS,
           "e2f_set_size": len(E2F),
           "protocol": "per line and dose, plate-balanced drug vs DMSO; selection on TRAIN "
                       "only; E2F fraction of the top-60 chord; transfer from the reference "
                       "RB1-wt line fitted at the same dose", "doses": {}}
    # controls from the pooled caches
    ctrl_data = {}
    for cl in PANEL:
        z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
        Xall = sparse.load_npz(f"{CDIR}/{cl}_X.npz")
        m = z["y"] == 0
        ctrl_data[cl] = (Xall[np.where(m)[0]], z["plates"][m])
    drug_data = {}
    for cl in PANEL:
        z = np.load(f"{DDIR}/{cl}_meta.npz", allow_pickle=True)
        drug_data[cl] = (sparse.load_npz(f"{DDIR}/{cl}_X.npz"),
                         np.array([doses.get(s, np.nan) for s in z["samples"]]), z["plates"])
    rng = np.random.default_rng(0)
    for dose in sorted(set(doses.values())):
        res["doses"][str(dose)] = {}
        balanced = {}
        for cl in PANEL:
            Xd, dvec, dpl = drug_data[cl]
            m = dvec == dose
            if m.sum() < 300:
                log(f"{PANEL[cl][0]} @ {dose}uM: only {int(m.sum())} cells, skipped")
                continue
            Xp, pp = Xd[np.where(m)[0]], dpl[m]
            Xc, cpl = ctrl_data[cl]
            keep = []
            for p in np.unique(pp):
                cand = np.where(cpl == p)[0]
                if len(cand):
                    keep.append(rng.choice(cand, min(int((pp == p).sum()), len(cand)),
                                           replace=False))
            Xb = normalize(sparse.vstack([Xp, Xc[np.concatenate(keep)]]).tocsr())
            y = np.concatenate([np.ones(Xp.shape[0], np.int8),
                                np.zeros(Xb.shape[0] - Xp.shape[0], np.int8)])
            sel = rng.permutation(len(y))
            balanced[cl] = (Xb[sel], y[sel])
        ref_fit = None
        for cl, (Xb, yb) in balanced.items():
            ct, st, e2f_fr = [], [], []
            for s in SEEDS:
                itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4,
                                            stratify=yb, random_state=s)
                Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
                order = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
                Xtr_d = np.asarray(Xtr[:, order].todense())
                Xte_d = np.asarray(Xte[:, order].todense())
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
                ct.append(roc_auc_score(yte, clf.decision_function(Xte_d)))
                bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(TOPK)]))
                st.append(single_auc(Xte_d[:, bi], yte))
                e2f_fr.append(sum(str(genes[j]) in E2F for j in order) / TOPK)
                if cl == REF and s == 0:
                    ref_fit = (order, clf)
            name, status = PANEL[cl]
            res["doses"][str(dose)][name] = {
                "rb1": status, "n_cells": int(len(yb)),
                "chord_auc": round(float(np.mean(ct)), 4),
                "best_single_auc": round(float(np.mean(st)), 4),
                "e2f_fraction_of_chord": round(float(np.mean(e2f_fr)), 3)}
            log(f"{name} ({status}) @ {dose}uM: chord {np.mean(ct):.4f} "
                f"single {np.mean(st):.4f} E2F {np.mean(e2f_fr):.2f}")
        if ref_fit and REF in balanced:
            order, clf = ref_fit
            for cl, (Xb, yb) in balanced.items():
                if cl == REF:
                    continue
                a = roc_auc_score(yb, clf.decision_function(np.asarray(Xb[:, order].todense())))
                res["doses"][str(dose)][PANEL[cl][0]]["transfer_auc_from_ref"] = \
                    round(float(max(a, 1 - a)), 4)
                log(f"  transfer @ {dose}uM -> {PANEL[cl][0]} ({PANEL[cl][1]}): {max(a,1-a):.4f}")
            res["doses"][str(dose)]["ref_chord_top15"] = [str(genes[j]) for j in order[:15]]
    json.dump(res, open(f"{OUTD}/results/tahoe_ribociclib_dose_panel.json", "w"), indent=2)
    log("DOSE PANEL COMPLETE")


if __name__ == "__main__":
    main()
