"""Shared pieces for the 4 December 2026 cancer-paper runs on gpucampus1.

Same protocol as the earlier scripts (tahoe_adagrasib_wide.py, tahoe_chord_survey.py): counts
normalised to 1e4 per cell and log1p, plate-wise balanced contrasts, top-60 features by folded
train AUC, L2 logistic regression on standardised members, transfer AUC with the sign kept.
"""
from __future__ import annotations
import itertools, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
TOPK, SEEDS, DET = 60, [0, 1, 2], 0.01
_t0 = time.time()


def log(m):
    print(f"[{time.time()-_t0:7.0f}s] {m}", flush=True)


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
    sel = rng.permutation(np.concatenate(keep)); return X[sel], y[sel], sel


def mass_auc_cols(Xtr, ytr, cols):
    """Folded single-gene train AUC for the given columns, by rank sums."""
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(len(cols))
    for lo in range(0, len(cols), 3000):
        sel = cols[lo:lo + 3000]
        r = rankdata(np.asarray(Xtr[:, sel].todense()), axis=0)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def detected(X, frac=DET):
    return np.where(np.asarray((X > 0).mean(axis=0)).ravel() >= frac)[0]


def single_auc(x, y):
    a = roc_auc_score(y, x); return max(a, 1 - a)


class Chord:
    """Top-K chord fitted on a training matrix: members, scaler, logistic weights, directions."""

    def __init__(self, Xtr, ytr, feat=None, k=TOPK):
        if feat is None:
            feat = detected(Xtr)
        aucs = mass_auc_cols(Xtr, ytr, feat)
        self.top = feat[np.argsort(aucs)[::-1][:k]]
        Xd = np.asarray(Xtr[:, self.top].todense())
        self.sc = StandardScaler().fit(Xd)
        self.clf = LogisticRegression(max_iter=3000, C=1.0).fit(self.sc.transform(Xd), ytr)
        self.dirs = np.sign(Xd[ytr == 1].mean(0) - Xd[ytr == 0].mean(0)); self.dirs[self.dirs == 0] = 1
        self.best_single = int(np.argmax([single_auc(Xd[:, j], ytr) for j in range(len(self.top))]))

    def score(self, X):
        return self.clf.decision_function(self.sc.transform(np.asarray(X[:, self.top].todense())))

    def auc(self, X, y):
        """Signed AUC, drug = 1; below 0.5 means the chord reads backwards here."""
        return float(roc_auc_score(y, self.score(X)))

    def single_auc_on(self, X, y):
        return single_auc(np.asarray(X[:, self.top[self.best_single]].todense()).ravel(), y)


def exact_perm(values, is_pos):
    """gap = mean(pos) - mean(other) and its one-sided exact p over every relabelling of that size."""
    v = np.asarray(values, float); lab = np.asarray(is_pos, bool)
    k, n = int(lab.sum()), len(lab)
    if k == 0 or k == n:
        return None, None, 0
    obs = float(v[lab].mean() - v[~lab].mean())
    stats = [v[list(c)].mean() - np.delete(v, list(c)).mean() for c in itertools.combinations(range(n), k)]
    return round(obs, 4), round(float(np.mean([s >= obs - 1e-12 for s in stats])), 4), len(stats)


def cellosaurus_ids(names):
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet").drop_duplicates("Cell_ID_Cellosaur")
    m = cl.set_index("cell_name").Cell_ID_Cellosaur.to_dict()
    missing = [n for n in names if n not in m]
    assert not missing, f"not in cell_line_metadata: {missing}"
    return {n: m[n] for n in names}


def extract_panel(cdir, lines, drugs, cap):
    """One scan of the atlas: reservoir-capped cells per (line, drug) into cdir/<cvcl>__<drug>_X.npz."""
    import pyarrow.dataset as pds, pyarrow.compute as pc
    os.makedirs(cdir, exist_ok=True)
    safe = lambda d: d.replace(" ", "_").replace("(", "").replace(")", "")
    todo = [(cl, d) for cl in lines for d in drugs if not os.path.exists(f"{cdir}/{cl}__{safe(d)}_meta.npz")]
    if not todo:
        log("panel cache complete, no scan"); return
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    if not os.path.exists(f"{cdir}/genes.npy"):
        np.save(f"{cdir}/genes.npy", gm.gene_symbol.to_numpy())
    need_lines = sorted({cl for cl, _ in todo}); need_drugs = sorted({d for _, d in todo})
    log(f"scan for {len(todo)} (line, drug) combinations: {len(need_lines)} lines, {need_drugs}")
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id").isin(need_lines) & pc.field("drug").isin(need_drugs)
    rng = np.random.default_rng(0)
    rows = {k: [] for k in todo}; seen = {k: 0 for k in todo}
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "drug", "plate", "cell_line_id"], filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, dr, p, cl in zip(batch.column("genes").to_pylist(), batch.column("expressions").to_pylist(),
                                   batch.column("drug").to_pylist(), batch.column("plate").to_pylist(),
                                   batch.column("cell_line_id").to_pylist()):
            key = (cl, dr)
            if key not in rows:
                continue
            seen[key] += 1
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            if len(rows[key]) < cap:
                rows[key].append((cc, vv, p))
            else:
                j = rng.integers(0, seen[key])
                if j < cap:
                    rows[key][j] = (cc, vv, p)
        if bi % 4000 == 0:
            log(f"batch {bi}: {sum(seen.values())} cells seen, {sum(len(v) for v in rows.values())} kept")
    n_genes = len(tok2col)
    for (cl, dr), lst in rows.items():
        ri, rj, rv, plates = [], [], [], []
        for n, (cc, vv, p) in enumerate(lst):
            ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist()); plates.append(p)
        X = sparse.csr_matrix((rv, (ri, rj)), shape=(len(lst), n_genes), dtype=np.float32)
        sparse.save_npz(f"{cdir}/{cl}__{safe(dr)}_X.npz", X)
        np.savez(f"{cdir}/{cl}__{safe(dr)}_meta.npz", plates=np.array(plates), seen=seen[(cl, dr)])
        log(f"cached {cl} {dr}: {len(lst)} of {seen[(cl, dr)]}")


def load_panel_contrast(cdir, cl, drug, veh_X=None, veh_plates=None):
    """Drug cells from the panel cache against vehicle cells (from the same cache unless given), balanced."""
    safe = lambda d: d.replace(" ", "_").replace("(", "").replace(")", "")
    Xd = sparse.load_npz(f"{cdir}/{cl}__{safe(drug)}_X.npz")
    pd_ = np.load(f"{cdir}/{cl}__{safe(drug)}_meta.npz", allow_pickle=True)["plates"].astype(str)
    if veh_X is None:
        veh_X = sparse.load_npz(f"{cdir}/{cl}__DMSO_TF_X.npz")
        veh_plates = np.load(f"{cdir}/{cl}__DMSO_TF_meta.npz", allow_pickle=True)["plates"].astype(str)
    X = sparse.vstack([veh_X, Xd]).tocsr()
    y = np.r_[np.zeros(veh_X.shape[0], np.int8), np.ones(Xd.shape[0], np.int8)]
    plates = np.concatenate([veh_plates, pd_])
    Xb, yb, _ = balance_platewise(normalize(X), y, plates)
    return Xb.tocsc(), yb
