"""Decomposition of the organ-identity chords, tested through the TCGA bridge.

For drug chords the question was where the within-line separation lives.
For identity chords the meaningful test is external: each gene subset is
fitted on the atlas's unperturbed cells and then applied UNCHANGED to bulk
TCGA primary tumours. A subset that holds up there is carrying tissue
biology, not culture or assay structure.

Per organ: full-60, disjoint rank bands, size-matched random draw. Each
scored twice - held-out atlas cells, and AUC on 9,369 TCGA primaries.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_decompose_organ.py
Out: results/tahoe_organ_decomposition.json
"""
from __future__ import annotations
import gzip, json, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
TDIR = "/media/tansel/PHEAVEN2/TCGA"
CDIR = f"{OUTD}/cache/dmso_atlas"
SITE_MAP = {"Bowel": ["colon", "rectum"], "Skin": ["skin"], "CNS/Brain": ["brain"],
            "Lung": ["lung"], "Pancreas": ["pancreas"], "Liver": ["liver"],
            "Breast": ["breast"], "Esophagus/Stomach": ["esophagus", "stomach"],
            "Uterus": ["uterus"]}
SEEDS = [0, 1, 2]
TRAIN_PER_SIDE = 8000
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


def main():
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    line_of = np.load(f"{CDIR}/meta.npz", allow_pickle=True)["line"]
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet").drop_duplicates("Cell_ID_Cellosaur")
    organ_of = cl.set_index("Cell_ID_Cellosaur").Organ.to_dict()
    y_organ = np.array([organ_of.get(l, "?") for l in line_of])
    organs = {o: sorted(set(line_of[y_organ == o])) for o in SITE_MAP}
    testable = [o for o, ls in organs.items() if len(ls) >= 2]
    log(f"testable organs: {testable}")

    # ---- pass 1: pick gene sets per organ per seed (atlas only) ----
    plans = {}
    rng = np.random.default_rng(0)
    det = np.asarray((X > 0).mean(axis=0)).ravel()
    detected = np.where(det >= 0.01)[0]
    for organ in testable:
        y_all = (y_organ == organ).astype(np.int8)
        plans[organ] = []
        for s in SEEDS:
            r2 = np.random.default_rng(200 + s)
            pos, neg = np.where(y_all == 1)[0], np.where(y_all == 0)[0]
            take = min(TRAIN_PER_SIDE, len(pos), len(neg))
            sel = r2.permutation(np.concatenate([r2.choice(pos, take, replace=False),
                                                 r2.choice(neg, take, replace=False)]))
            itr, ite = train_test_split(np.arange(len(sel)), test_size=0.4,
                                        stratify=y_all[sel], random_state=s)
            Xtr, ytr = X[sel][itr], y_all[sel][itr]
            Xte, yte = X[sel][ite], y_all[sel][ite]
            order = np.argsort(mass_auc(Xtr, ytr))[::-1]
            sets = {"full_60": order[:60], "rank_1_20": order[:20], "rank_21_40": order[20:40],
                    "rank_41_60": order[40:60], "rank_61_120": order[60:120],
                    "rank_121_300": order[120:300], "rank_301_600": order[300:600],
                    "random_60": r2.choice(detected, 60, replace=False)}
            plans[organ].append({"sets": sets, "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte})
        log(f"{organ}: gene sets chosen")

    needed = {genes[c] for organ in plans for p in plans[organ] for cols in p["sets"].values() for c in cols}
    log(f"TCGA genes needed: {len(needed)}")

    # ---- load TCGA once ----
    pm = pd.read_csv(f"{TDIR}/gencode.v23.annotation.gene.probemap", sep="\t")
    id2sym = dict(zip(pm.id, pm.gene))
    ph = pd.read_csv(f"{TDIR}/TcgaTargetGTEX_phenotype.txt.gz", sep="\t",
                     compression="gzip", encoding="latin-1")
    ph.columns = [c.strip().lstrip("_") for c in ph.columns]
    tc = ph[(ph["study"] == "TCGA") & (ph["sample_type"].str.contains("Primary", na=False))]
    site = dict(zip(tc["sample"], tc["primary_site"].astype(str)))
    rows, syms = [], []
    with gzip.open(f"{TDIR}/tcga_RSEM_gene_tpm.gz", "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        samples = header[1:]
        keep = [i for i, s in enumerate(samples) if s in site]
        for line in f:
            eid = line[:line.index("\t")]
            sym = id2sym.get(eid)
            if sym in needed:
                v = line.rstrip("\n").split("\t")[1:]
                rows.append(np.array([float(v[i]) for i in keep], dtype=np.float32)); syms.append(sym)
    M = np.vstack(rows)
    sites = np.array([site[samples[i]].lower() for i in keep])
    Z = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-9)
    sym_idx = {}
    for i, s in enumerate(syms):
        sym_idx.setdefault(s, i)
    log(f"TCGA matrix: {M.shape[0]} genes x {M.shape[1]} tumours")

    # ---- pass 2: fit each set, score atlas + TCGA ----
    res = {"question": "does the TCGA bridge survive decomposition of the organ chord?",
           "n_tumours": int(M.shape[1]), "seeds": SEEDS, "organs": {}}
    for organ in testable:
        pats = SITE_MAP[organ]
        y_t = np.array([any(p in s for p in pats) for s in sites], dtype=np.int8)
        if y_t.sum() < 20:
            log(f"{organ}: only {int(y_t.sum())} tumours, skipped"); continue
        acc = {}
        for p in plans[organ]:
            for label, cols in p["sets"].items():
                a = np.asarray(p["Xtr"][:, cols].todense())
                sc = StandardScaler().fit(a)
                clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(a), p["ytr"])
                atlas = roc_auc_score(p["yte"], clf.decision_function(
                    sc.transform(np.asarray(p["Xte"][:, cols].todense()))))
                idx = [sym_idx.get(genes[c]) for c in cols]
                ok = [k for k, j in enumerate(idx) if j is not None]
                score = np.zeros(Z.shape[1])
                for k in ok:
                    score += clf.coef_[0][k] * Z[idx[k]]
                t = roc_auc_score(y_t, score)
                d = acc.setdefault(label, {"atlas": [], "tcga": [], "n": len(cols), "found": len(ok)})
                d["atlas"].append(atlas); d["tcga"].append(max(t, 1 - t))
        res["organs"][organ] = {
            "n_lines": len(organs[organ]), "n_tumours": int(y_t.sum()),
            "sets": {k: {"n_genes": d["n"], "genes_in_tcga": d["found"],
                         "atlas_auc": round(float(np.mean(d["atlas"])), 4),
                         "tcga_auc": round(float(np.mean(d["tcga"])), 4)}
                     for k, d in acc.items()}}
        line = " | ".join(f"{k}: atlas {d['atlas_auc']:.3f} tcga {d['tcga_auc']:.3f}"
                          for k, d in res["organs"][organ]["sets"].items())
        log(f"{organ} ({int(y_t.sum())} tumours) {line}")
    json.dump(res, open(f"{OUTD}/results/tahoe_organ_decomposition.json", "w"), indent=2)
    log("ORGAN DECOMPOSITION COMPLETE")


if __name__ == "__main__":
    main()
