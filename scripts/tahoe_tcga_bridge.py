"""The TCGA bridge: Tahoe baseline organ chords applied to bulk TCGA tumours.

Per organ with >=2 Tahoe lines: fit an organ-vs-rest chord on ALL of that
organ's DMSO cells (no Tahoe holdout; TCGA is the held-out data), keeping
the 60 genes and the logistic coefficients over z-scored features. Then, on
TCGA primary tumours (Xena Toil RSEM log2 TPM), z-score each chord gene
across tumours and score every tumour with the fixed coefficients. Report
AUC for organ tumours vs all other primary tumours, beside the best single
gene chosen on Tahoe. Site mapping from the Xena phenotype's primary site.

Cross-platform note recorded in the output: units differ (CP10K log1p per
cell vs bulk log2 TPM), so features are z-scored within each cohort and the
fixed coefficients carry the chord; AUC is rank-based, so cohort z-scoring
is the standard signature-transfer convention.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_tcga_bridge.py
Out: results/tahoe_tcga_bridge.json
"""
from __future__ import annotations
import gzip, json, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
TDIR = "/media/tansel/PHEAVEN2/TCGA"
CDIR = f"{OUTD}/cache/dmso_atlas"
TOPK = 60
TRAIN_PER_SIDE = 8000
SITE_MAP = {  # organ -> lowercase primary-site substrings
    "Bowel": ["colon", "rectum"], "Skin": ["skin"], "CNS/Brain": ["brain"],
    "Lung": ["lung"], "Pancreas": ["pancreas"], "Liver": ["liver"],
    "Breast": ["breast"], "Esophagus/Stomach": ["esophagus", "stomach"],
    "Uterus": ["uterus"],
}
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def fit_organ_chords():
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    line_of = np.load(f"{CDIR}/meta.npz", allow_pickle=True)["line"]
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet").drop_duplicates("Cell_ID_Cellosaur")
    organ_of = cl.set_index("Cell_ID_Cellosaur").Organ.to_dict()
    y_organ = np.array([organ_of.get(l, "?") for l in line_of])
    rng = np.random.default_rng(0)
    chords = {}
    for organ in SITE_MAP:
        pos = np.where(y_organ == organ)[0]
        if len(set(line_of[pos])) < 2:
            continue
        neg = np.where(y_organ != organ)[0]
        take = min(TRAIN_PER_SIDE, len(pos), len(neg))
        sel = rng.permutation(np.concatenate([rng.choice(pos, take, replace=False),
                                              rng.choice(neg, take, replace=False)]))
        Xtr, ytr = X[sel], (y_organ[sel] == organ).astype(np.int8)
        aucs = mass_auc(Xtr, ytr)
        order = np.argsort(aucs)[::-1][:TOPK]
        Xd = np.asarray(Xtr[:, order].todense())
        sc = StandardScaler().fit(Xd)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Xd), ytr)
        # best single gene chosen on Tahoe train
        singles = [max(roc_auc_score(ytr, Xd[:, j]), 1 - roc_auc_score(ytr, Xd[:, j]))
                   for j in range(len(order))]
        bi = int(np.argmax(singles))
        chords[organ] = {"genes": [str(genes[j]) for j in order],
                         "coef": clf.coef_[0].tolist(),
                         "best_single_gene": str(genes[order[bi]]),
                         "tahoe_train_auc": round(float(max(
                             roc_auc_score(ytr, clf.decision_function(sc.transform(Xd))), 0.5)), 4)}
        log(f"fit {organ}: top gene {genes[order[0]]}, single-ref {genes[order[bi]]}")
    return chords


def load_tcga(needed_symbols):
    pm = pd.read_csv(f"{TDIR}/gencode.v23.annotation.gene.probemap", sep="\t")
    id2sym = dict(zip(pm.id, pm.gene))
    ph = pd.read_csv(f"{TDIR}/TcgaTargetGTEX_phenotype.txt.gz", sep="\t",
                     compression="gzip", encoding="latin-1")
    ph.columns = [c.strip().lstrip("_") for c in ph.columns]
    tcga = ph[(ph["study"] == "TCGA") & (ph["sample_type"].str.contains("Primary", na=False))]
    site = dict(zip(tcga["sample"], tcga["primary_site"].astype(str)))
    log(f"TCGA primary tumours in phenotype: {len(site)}")
    rows, symbols = [], []
    with gzip.open(f"{TDIR}/tcga_RSEM_gene_tpm.gz", "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        samples = header[1:]
        keep_cols = [i for i, s in enumerate(samples) if s in site]
        for line in f:
            eid = line[:line.index("\t")]
            sym = id2sym.get(eid)
            if sym in needed_symbols:
                vals = line.rstrip("\n").split("\t")[1:]
                rows.append(np.array([float(vals[i]) for i in keep_cols], dtype=np.float32))
                symbols.append(sym)
    M = np.vstack(rows)                      # genes x samples
    samp = [samples[i] for i in keep_cols]
    sites = np.array([site[s].lower() for s in samp])
    log(f"TCGA matrix: {M.shape[0]} chord genes x {len(samp)} tumours")
    return M, symbols, sites


def main():
    chords = fit_organ_chords()
    needed = set(g for c in chords.values() for g in c["genes"])
    M, symbols, sites = load_tcga(needed)
    sym_idx = {}
    for i, s in enumerate(symbols):
        sym_idx.setdefault(s, i)             # first occurrence
    # z-score each gene across tumours
    Z = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)
    res = {"protocol": "chord fitted on all Tahoe lines of the organ; fixed coefficients "
                       "applied to per-cohort z-scored bulk TCGA log2 TPM; AUC organ tumours "
                       "vs all other primary tumours", "organs": {}}
    for organ, c in chords.items():
        pats = SITE_MAP[organ]
        y = np.array([any(p in s for p in pats) for s in sites], dtype=np.int8)
        if y.sum() < 20:
            res["organs"][organ] = {"note": f"only {int(y.sum())} tumours matched"}
            continue
        idx = [sym_idx.get(g) for g in c["genes"]]
        ok = [k for k, j in enumerate(idx) if j is not None]
        score = np.zeros(Z.shape[1])
        for k in ok:
            score += c["coef"][k] * Z[idx[k]]
        auc = roc_auc_score(y, score)
        bg = c["best_single_gene"]
        s_auc = None
        if bg in sym_idx:
            a = roc_auc_score(y, Z[sym_idx[bg]])
            s_auc = round(float(max(a, 1 - a)), 4)
        res["organs"][organ] = {
            "n_tumours": int(y.sum()), "n_other": int((1 - y).sum()),
            "genes_found_in_tcga": len(ok), "chord_auc_tcga": round(float(auc), 4),
            "best_single_gene_tahoe_choice": bg, "single_auc_tcga": s_auc,
            "chord_top10": c["genes"][:10]}
        log(f"{organ}: TCGA AUC {auc:.4f} ({int(y.sum())} tumours; single {bg} {s_auc})")
    json.dump(res, open(f"{OUTD}/results/tahoe_tcga_bridge.json", "w"), indent=2)
    log("TCGA BRIDGE COMPLETE")


if __name__ == "__main__":
    main()
