"""DeepMapper (1 gene/pixel) vs collision packing (k genes/pixel): does packing identify MORE genes?

Tests the hypothesis that putting several genes under one pixel raises gene-discovery RECALL (a hot pixel
surfaces all its genes at once), and that the benefit needs MEANINGFUL collisions: random packing drags in
passenger genes (recall up, precision down), while correlation-MODULE packing groups co-expressed genes so
a hot pixel is a real module. Ground truth = the 186 ribosomal-protein genes that drive CD4 memory.

For each (k, packing): build packed pixel features (pixel value = mean of member genes), measure
- classification AUC (memory vs rest, 5-fold CV) -> does accuracy survive packing?
- at a fixed identification budget B (rank pixels by |logistic coef|, accumulate member genes to B):
  recall = ribosomal genes recovered / 186; precision-enrichment = ribosomal fraction / genome base rate.

Run: conda run -n deepmapper python bench/packing_recall_experiment.py
Out: results/attribution_de/packing_recall.json
"""
from __future__ import annotations
import os, sys, json, re, warnings
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from pydeepmapper.io import load_10x_populations

OUT = "results/attribution_de"; RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
KS = [1, 4, 8, 16]; BUDGETS = [100, 200, 500]


def cv_auc(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, X, y, scoring="roc_auc",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean())


def pack_features(Xz, assign, P):
    """Mean-aggregate genes sharing a pixel. Xz: cells x genes (log-norm). assign: gene->pixel in [0,P)."""
    cells = Xz.shape[0]; Xp = np.zeros((cells, P), np.float32); cnt = np.bincount(assign, minlength=P)
    np.add.at(Xp.T, assign, Xz.T)
    cnt[cnt == 0] = 1
    return Xp / cnt[None, :]


def recall_precision(importance, assign, ribo_mask, P, budgets):
    """Rank pixels by importance; accumulate member genes until budget B; recall/precision vs ribosomal."""
    order = np.argsort(importance)[::-1]
    members = [np.where(assign == p)[0] for p in range(P)]
    picked, out = [], {}
    bset = sorted(budgets); bi = 0
    for p in order:
        picked.extend(members[p].tolist())
        while bi < len(bset) and len(picked) >= bset[bi]:
            sel = np.array(picked[:bset[bi]])
            n_rib = int(ribo_mask[sel].sum())
            out[bset[bi]] = {"recall": round(n_rib / int(ribo_mask.sum()), 3),
                             "n_identified": int(len(sel)), "n_ribosomal_hit": n_rib,
                             "precision": round(n_rib / len(sel), 3)}
            bi += 1
        if bi >= len(bset):
            break
    return out


def main():
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)   # CP10K+log1p
    X = np.asarray(ds.X, np.float32); genes = np.array([str(g) for g in ds.var_names])
    y = (ds.y == ds.label_names.index("Memory")).astype(int)
    det = (X > 0).mean(0) >= 0.05                                  # detected-gene universe
    X = X[:, det]; genes = genes[det]
    ribo = np.array([bool(RIBO.match(g)) for g in genes]); F = len(genes)
    base = float(ribo.sum() / F)
    Xz = StandardScaler().fit_transform(X).astype(np.float32)      # z-scored genes for module clustering
    rng = np.random.default_rng(0)
    res = {"n_genes_detected": int(F), "n_ribosomal": int(ribo.sum()),
           "genome_base_rate": round(base, 4), "budgets": BUDGETS, "configs": []}

    for k in KS:
        P = max(1, F // k)
        schemes = ["bijective"] if k == 1 else ["random", "module"]
        for scheme in schemes:
            if k == 1:
                assign = np.arange(F)                              # DeepMapper: 1 gene/pixel
            elif scheme == "random":
                assign = rng.integers(0, P, size=F)
            else:                                                   # correlation-module packing
                km = MiniBatchKMeans(n_clusters=P, random_state=0, batch_size=2048, n_init=3, max_iter=50)
                assign = km.fit_predict(Xz.T)                      # cluster GENES by z-scored profile
            Xp = X if k == 1 else pack_features(X, assign, P)
            auc = cv_auc(Xp, y)
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xp, y)
            imp = np.abs(clf.named_steps["logisticregression"].coef_.ravel())
            rp = recall_precision(imp, assign, ribo, Xp.shape[1], BUDGETS)
            res["configs"].append({
                "k": k, "packing": scheme, "n_pixels": int(Xp.shape[1]),
                "avg_genes_per_pixel": round(F / Xp.shape[1], 2),
                "classification_auc": round(auc, 3), "by_budget": rp})
            print(f"k={k:2d} {scheme:9s} pixels={Xp.shape[1]:5d} AUC={auc:.3f} "
                  f"| B=200 recall={rp[200]['recall']:.3f} precision={rp[200]['precision']:.3f} "
                  f"(base {base:.3f})", flush=True)

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/packing_recall.json", "w"), indent=2)
    print("DONE -> packing_recall.json", flush=True)


if __name__ == "__main__":
    main()
