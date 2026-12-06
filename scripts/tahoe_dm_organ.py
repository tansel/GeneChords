"""DeepMapper arm for the organ-identity chords, with intersection decomposition.

Adds to the organ analysis what the bortezomib run added to the drug side:
attribution-selected membership, the overlap with univariate selection, and
the decomposition that says whether the shared genes are the ones carrying
the signal. Every gene set is scored twice - held-out atlas cells and, the
test that matters for identity, bulk TCGA primary tumours.

Two organs, chosen for opposite reasons: Skin (best bridge performer, 0.995)
and Bowel (most lines, 9). One seed each; attribution is the expensive step.

Run: ~/miniconda3/envs/dmcmp/bin/python tahoe_dm_organ.py
Out: results/tahoe_organ_dm_decomposition.json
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
ORGANS = {"Skin": ["skin"], "Bowel": ["colon", "rectum"]}
TOPK = 60
N_CELLS = 6000
SEED = 0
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
    from pydeepmapper.config import DeepMapperConfig, BackboneSpec
    from pydeepmapper.runner import run as dm_run

    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    gi = {g: i for i, g in enumerate(genes)}
    line_of = np.load(f"{CDIR}/meta.npz", allow_pickle=True)["line"]
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet").drop_duplicates("Cell_ID_Cellosaur")
    organ_of = cl.set_index("Cell_ID_Cellosaur").Organ.to_dict()
    y_organ = np.array([organ_of.get(l, "?") for l in line_of])

    plans = {}
    for organ in ORGANS:
        y_all = (y_organ == organ).astype(np.int8)
        rng = np.random.default_rng(SEED)
        pos, neg = np.where(y_all == 1)[0], np.where(y_all == 0)[0]
        take = min(N_CELLS // 2, len(pos), len(neg))
        sel = rng.permutation(np.concatenate([rng.choice(pos, take, replace=False),
                                              rng.choice(neg, take, replace=False)]))
        itr, ite = train_test_split(np.arange(len(sel)), test_size=0.4,
                                    stratify=y_all[sel], random_state=SEED)
        Xtr, ytr = X[sel][itr], y_all[sel][itr]
        Xte, yte = X[sel][ite], y_all[sel][ite]
        uni = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
        log(f"{organ}: {len(sel)} cells; univariate set chosen; running attribution")
        cfg = DeepMapperConfig(n_passes=3, epochs=25, top_k=Xtr.shape[1], seed=SEED,
                               backbone=BackboneSpec(kind="cnn"))
        f = dm_run(np.asarray(Xtr.todense(), dtype=np.float32), ytr, cfg,
                   feature_names=list(genes))
        dm = [str(n) for n, _s, _m in f.ranking(TOPK)]
        dm_cols = np.array([gi[g] for g in dm if g in gi])
        uni_names = {genes[c] for c in uni}
        inter = sorted(uni_names & set(dm))
        plans[organ] = {
            "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte,
            "sets": {"univariate_60": uni, "deepmapper_60": dm_cols,
                     "intersection": np.array([gi[g] for g in inter]),
                     "univariate_exclusive": np.array([c for c in uni if genes[c] not in set(dm)]),
                     "deepmapper_exclusive": np.array([gi[g] for g in dm if g not in uni_names])},
            "jaccard": round(len(inter) / len(uni_names | set(dm)), 3),
            "intersection_genes": inter, "dm_top15": dm[:15]}
        log(f"{organ}: Jaccard {plans[organ]['jaccard']} | shared {len(inter)} genes")

    needed = {genes[c] for o in plans for cols in plans[o]["sets"].values() for c in cols}
    pm = pd.read_csv(f"{TDIR}/gencode.v23.annotation.gene.probemap", sep="\t")
    id2sym = dict(zip(pm.id, pm.gene))
    ph = pd.read_csv(f"{TDIR}/TcgaTargetGTEX_phenotype.txt.gz", sep="\t",
                     compression="gzip", encoding="latin-1")
    ph.columns = [c.strip().lstrip("_") for c in ph.columns]
    tc = ph[(ph["study"] == "TCGA") & (ph["sample_type"].str.contains("Primary", na=False))]
    site = dict(zip(tc["sample"], tc["primary_site"].astype(str)))
    rows, syms = [], []
    with gzip.open(f"{TDIR}/tcga_RSEM_gene_tpm.gz", "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        samples = header[1:]
        keep = [i for i, s in enumerate(samples) if s in site]
        for line in fh:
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

    res = {"organs": {}, "seed": SEED, "topK": TOPK,
           "question": "for identity chords, do the two selectors agree, and does the "
                       "shared core carry the TCGA transfer?"}
    for organ, p in plans.items():
        pats = ORGANS[organ]
        y_t = np.array([any(q in s for q in pats) for s in sites], dtype=np.int8)
        entry = {"jaccard": p["jaccard"], "n_tumours": int(y_t.sum()),
                 "intersection_genes": p["intersection_genes"],
                 "deepmapper_top15": p["dm_top15"], "sets": {}}
        for label, cols in p["sets"].items():
            if len(cols) == 0:
                continue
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
            entry["sets"][label] = {"n_genes": int(len(cols)), "genes_in_tcga": len(ok),
                                    "atlas_auc": round(float(atlas), 4),
                                    "tcga_auc": round(float(max(t, 1 - t)), 4)}
            log(f"{organ} {label:22} n={len(cols):3d} atlas {atlas:.3f} tcga {max(t,1-t):.3f}")
        res["organs"][organ] = entry
    json.dump(res, open(f"{OUTD}/results/tahoe_organ_dm_decomposition.json", "w"), indent=2)
    log("ORGAN DM DECOMPOSITION COMPLETE")


if __name__ == "__main__":
    main()
