"""Multi-seed robustness for the 1-gene/pixel vs k-gene/pixel packing probe, across three ground-truth
gene sets, each on the dataset where it drives the task:
  - ribosomal (132) : CD4 memory-vs-rest  (sorted 10x)
  - ISG       (~20) : IFN-beta stim-vs-ctrl (Kang GSE96583)
  - exhaustion (8)  : TIL-vs-blood CD8     (Guo GSE99254)

For each task x k x packing(random|module) we average over 5 seeds (cell subsample + packing/clustering
seed) and report mean+/-std of classification AUC and recall/precision of the truth set at a fixed
gene-identification budget. Tests whether module packing reliably (a) preserves AUC and (b) raises
discovery recall over DeepMapper's bijective 1-gene/pixel, while random packing does not.

Run: conda run -n deepmapper python bench/packing_robustness.py
Out: results/attribution_de/packing_robustness.json
"""
from __future__ import annotations
import os, sys, io, gzip, re, json, tarfile, warnings
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.io import mmread
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from pydeepmapper.io import load_10x_populations

ROOT = "/Users/tansel/Dev/Bloodbank/ECDAD-Meta/projects/deepmapper"
OUT = f"{ROOT}/results/attribution_de"
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
ISG = {"ISG15","IFI6","IFIT1","IFIT3","MX1","MX2","OAS1","OAS2","RSAD2","ISG20","IRF7","STAT1",
       "IFI44","IFI44L","LY6E","IFITM3","TNFSF10","CXCL10","GBP1","APOBEC3A","OASL","BST2","GBP5","HERC5"}
EXH = {"PDCD1","HAVCR2","LAG3","TIGIT","CTLA4","TOX","ENTPD1","LAYN"}
KS = [1, 4, 8, 16]; BUDGETS = [100, 200]; SEEDS = range(5)


def cv_auc(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, X, y, scoring="roc_auc",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean())


def pack_features(X, assign, P):
    Xp = np.zeros((X.shape[0], P), np.float32); cnt = np.bincount(assign, minlength=P).astype(np.float32)
    np.add.at(Xp.T, assign, X.T); cnt[cnt == 0] = 1
    return Xp / cnt[None, :]


def recall_precision(importance, assign, truth, P, budgets):
    order = np.argsort(importance)[::-1]; members = [np.where(assign == p)[0] for p in range(P)]
    picked, out = [], {}; bset = sorted(budgets); bi = 0
    for p in order:
        picked.extend(members[p].tolist())
        while bi < len(bset) and len(picked) >= bset[bi]:
            sel = np.array(picked[:bset[bi]]); nt = int(truth[sel].sum())
            out[bset[bi]] = {"recall": nt / int(truth.sum()), "precision": nt / len(sel)}
            bi += 1
        if bi >= len(bset):
            break
    return out


# ---- task loaders: return (X log-norm cells x genes, y, gene symbols) ----
def load_ribo(seed):
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=seed)
    y = (ds.y == ds.label_names.index("Memory")).astype(int)
    return np.asarray(ds.X, np.float32), y, np.array([str(g) for g in ds.var_names])


def load_isg(seed, n_per=1500):
    D = f"{ROOT}/bench/c5_kang/data"; RAW = f"{D}/GSE96583_RAW.tar"
    sym = pd.read_csv(f"{D}/GSE96583_batch2.genes.tsv.gz", sep="\t", header=None).iloc[:, 1].astype(str).to_numpy()
    def lane(name):
        with tarfile.open(RAW) as t:
            return mmread(io.BytesIO(gzip.decompress(t.extractfile(name).read()))).tocsc()  # genes x cells
    Mc, Ms = lane("GSM2560248_2.1.mtx.gz"), lane("GSM2560249_2.2.mtx.gz")
    rng = np.random.default_rng(seed)
    ci = rng.choice(Mc.shape[1], n_per, replace=False); si = rng.choice(Ms.shape[1], n_per, replace=False)
    X = np.vstack([Mc[:, ci].toarray().T, Ms[:, si].toarray().T]).astype(np.float32)
    y = np.r_[np.zeros(n_per), np.ones(n_per)].astype(int)
    lib = X.sum(1, keepdims=True); lib[lib == 0] = 1
    return np.log1p(X / lib * 1e4), y, sym


def load_exh(seed):
    df = pd.read_csv(f"{ROOT}/bench/independent_validation/data/GSE99254_NSCLC.TCell.TPM.txt.gz", sep="\t")
    sym = df["symbol"].astype(str).to_numpy(); cells = list(df.columns[2:])
    NAME = re.compile(r"^([NPT])T([CHRY])(\d+)")
    keep, y = [], []
    for i, c in enumerate(cells):
        m = NAME.match(c)
        if m and m.group(2) == "C" and m.group(1) in ("T", "P") and "-" in c:
            keep.append(i); y.append(1 if m.group(1) == "T" else 0)
    M = df.iloc[:, 2:].to_numpy(np.float32).T[np.array(keep)]
    lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
    return np.log1p(M / lib * 1e6), np.array(y), sym


def truth_mask(genes, spec):
    if spec is RIBO:
        return np.array([bool(RIBO.match(g)) for g in genes])
    up = np.char.upper(genes.astype(str))
    return np.isin(up, list(spec))


def run_task(name, loader, spec):
    agg = {}                                                       # (k,packing) -> lists over seeds
    F0 = None
    for seed in SEEDS:
        X, y, genes = loader(seed)
        det = (X > 0).mean(0) >= 0.05
        X = X[:, det]; genes = genes[det]; truth = truth_mask(genes, spec); F = len(genes); F0 = F
        Xz = StandardScaler().fit_transform(X).astype(np.float32)
        # gene profiles (z-scored, cells->50 PCs) for fast, scale-free module clustering
        gp = PCA(n_components=min(50, X.shape[0]), random_state=seed).fit_transform(Xz.T).astype(np.float32)
        rng = np.random.default_rng(seed)
        for k in KS:
            P = max(1, F // k)
            for packing in (["bijective"] if k == 1 else ["random", "module"]):
                if k == 1:
                    assign = np.arange(F)
                elif packing == "random":
                    assign = rng.integers(0, P, size=F)
                else:
                    assign = MiniBatchKMeans(n_clusters=P, random_state=seed, batch_size=2048,
                                             n_init=2, max_iter=40).fit_predict(gp)
                Xp = X if k == 1 else pack_features(X, assign, P)
                auc = cv_auc(Xp, y, seed)
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xp, y)
                imp = np.abs(clf.named_steps["logisticregression"].coef_.ravel())
                rp = recall_precision(imp, assign, truth, Xp.shape[1], BUDGETS)
                key = f"k{k}_{packing}"
                agg.setdefault(key, {"auc": [], "r100": [], "r200": [], "p200": []})
                agg[key]["auc"].append(auc); agg[key]["r100"].append(rp[100]["recall"])
                agg[key]["r200"].append(rp[200]["recall"]); agg[key]["p200"].append(rp[200]["precision"])
    ms = lambda a: [round(float(np.mean(a)), 3), round(float(np.std(a)), 3)]
    out = {"n_genes_detected": int(F0), "n_truth": int(truth.sum()), "truth_base_rate": round(truth.sum()/F0, 4),
           "n_seeds": len(list(SEEDS)), "results": {k: {m: ms(v[m]) for m in v} for k, v in agg.items()}}
    print(f"\n## {name}  (universe {F0} genes, truth {int(truth.sum())}, base {truth.sum()/F0:.3f})", flush=True)
    print(f"{'config':14} {'AUC(mean+/-sd)':>16} {'recall@200':>14} {'prec@200':>14}", flush=True)
    for key, v in out["results"].items():
        print(f"{key:14} {v['auc'][0]:.3f}+/-{v['auc'][1]:.3f}   {v['r200'][0]:.3f}+/-{v['r200'][1]:.3f}   "
              f"{v['p200'][0]:.3f}+/-{v['p200'][1]:.3f}", flush=True)
    return out


def main():
    allres = {}
    for name, loader, spec in [("ribosomal", load_ribo, RIBO), ("ISG", load_isg, ISG),
                               ("exhaustion", load_exh, EXH)]:
        allres[name] = run_task(name, loader, spec)
    os.makedirs(OUT, exist_ok=True)
    json.dump(allres, open(f"{OUT}/packing_robustness.json", "w"), indent=2)
    print("\nDONE -> packing_robustness.json", flush=True)


if __name__ == "__main__":
    main()
