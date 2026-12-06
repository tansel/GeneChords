"""What do the non-coding features the chord did NOT pick achieve?

The first random control drew 180 non-coding features from the whole non-coding
pool, which lets it draw the chord's own members: NEAT1 and MALAT1 can land in
the "random" set. That inflates it and makes the comparison partly circular. It
also ran three draws, so its spread (sd 0.058) was as large as some of the
differences being discussed.

This draws only from non-coding features that no fitted chord selected, over 20
draws. The excluded set is the union, per split, of the top 180 non-coding
features and the non-coding members of the top 180 on the full feature set, so
a draw cannot contain anything either chord chose. Selection happens on the
training split alone, so the exclusion carries no information from the cells
the model is scored on.

The bands answer the question the random draw cannot: whether the signal is
concentrated in the chosen 180 or spread through the non-coding annotation.
Ranks 181-360 and 361-540 are fitted the same way. If the second band scores
near the first, the chord is one sample of a broad signal; if it falls away,
the ranking is finding something specific.

Each band also reports how strong its members are ONE AT A TIME, measured on
the same 40% of cells the collective AUC is scored on rather than on the
training split that ranked them. That is the comparison the claim needs: if a
band's best single gene reaches 0.52 on the scored cells and 180 of them
together reach 0.74 on those same cells, the two numbers can be set side by
side without a change of population between them.

Reported with and without the mitochondrial rRNAs, because MT-RNR1 and MT-RNR2
are non-coding by biotype and are this line's best single genes.
"""
import json, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CACHE2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
SPLITS = [0, 1, 2]
N_DRAWS = 20
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

z = np.load(f"{CACHE2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str); y = z["y"].astype(int); plates = z["plates"]
X = sparse.load_npz(f"{CACHE2}_X.npz")
rng = np.random.default_rng(0)
pos = np.where(y == 1)[0]; keep = [pos]
for p in np.unique(plates[pos]):
    c = np.where((y == 0) & (plates == p))[0]
    if len(c):
        keep.append(rng.choice(c, min(int((plates[pos] == p).sum()), len(c)), replace=False))
sel = np.sort(np.concatenate(keep)); X, y = X[sel], y[sel]
tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
Xn = sparse.diags(1e4/tot) @ X; Xn.data = np.log1p(Xn.data)
bmap = np.load(f"{OUTD}/gene_biotypes.npz", allow_pickle=True)
bt = dict(zip(bmap["genes"].astype(str), bmap["biotype"].astype(str)))
biot = np.array([bt.get(g, "") for g in genes])
detect = np.asarray((Xn > 0).mean(axis=0)).ravel()
cand = detect >= 0.01
mito = np.array([g.startswith("MT-") for g in genes])
Xd = np.asarray(Xn.todense())


def rank_on_train(cols, tr):
    sub = Xd[np.ix_(tr, cols)]
    n1 = int(y[tr].sum()); n0 = len(tr) - n1
    a = np.empty(len(cols))
    for j in range(sub.shape[1]):
        r = rankdata(sub[:, j])
        a[j] = (r[y[tr] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.asarray(cols)[np.argsort(-np.abs(a - 0.5))]


def solo_auc(pick, te):
    """Each feature's own AUC on the scored cells, not on the ranking split."""
    n1 = int(y[te].sum()); n0 = len(te) - n1
    out = np.empty(len(pick))
    for j, c in enumerate(pick):
        r = rankdata(Xd[te, c])
        a = (r[y[te] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        out[j] = max(a, 1 - a)
    return out


def score(pick, tr, te):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xd[np.ix_(tr, pick)], y[tr])
    return roc_auc_score(y[te], m.predict_proba(Xd[np.ix_(te, pick)])[:, 1])


res = {"n_draws": N_DRAWS, "splits": SPLITS, "variants": {}}
for vname, drop_mt in (("with MT", False), ("no MT", True)):
    ncc = np.where(cand & (biot != "protein_coding") & (biot != "")
                   & (~mito if drop_mt else True))[0]
    allc = np.where(cand & (~mito if drop_mt else True))[0]
    log(f"{vname}: {len(ncc):,} non-coding candidates")
    acc = {"chord top 180": [], "band 181-360": [], "band 361-540": [],
           "random 180, chord members excluded": []}
    solo = {k: [] for k in acc}
    pool_sizes = []
    for s in SPLITS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                                  stratify=y, random_state=s)
        order = rank_on_train(ncc, tr)
        full_order = rank_on_train(allc, tr)
        nc_in_full = [c for c in full_order[:180]
                      if biot[c] != "protein_coding" and biot[c] != ""]
        acc["chord top 180"].append(score(order[:180], tr, te))
        solo["chord top 180"].append(solo_auc(order[:180], te))
        acc["band 181-360"].append(score(order[180:360], tr, te))
        solo["band 181-360"].append(solo_auc(order[180:360], te))
        if len(order) >= 540:
            acc["band 361-540"].append(score(order[360:540], tr, te))
            solo["band 361-540"].append(solo_auc(order[360:540], te))
        banned = set(order[:180].tolist()) | set(nc_in_full)
        pool = np.array([c for c in ncc if c not in banned])
        pool_sizes.append(len(pool))
        for d in range(N_DRAWS):
            r = np.random.default_rng(10_000 + 97 * s + d).choice(pool, 180,
                                                                  replace=False)
            acc["random 180, chord members excluded"].append(score(r, tr, te))
            if d == 0:
                solo["random 180, chord members excluded"].append(solo_auc(r, te))
    res["variants"][vname] = {"n_noncoding": int(len(ncc)),
                              "random_pool_size": int(np.mean(pool_sizes)),
                              "arms": {}}
    for k, v in acc.items():
        if not v:
            continue
        res["variants"][vname]["arms"][k] = {
            "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4),
            "min": round(float(np.min(v)), 4), "max": round(float(np.max(v)), 4),
            "n": len(v)}
        s_all = np.concatenate(solo[k]) if solo.get(k) else None
        if s_all is not None and len(s_all):
            res["variants"][vname]["arms"][k].update(
                solo_median=round(float(np.median(s_all)), 4),
                solo_max=round(float(np.max(s_all)), 4),
                solo_frac_under_0_55=round(float((s_all < 0.55).mean()), 3))
        log(f"  {k:<38} {np.mean(v):.4f}  sd {np.std(v):.4f}  n={len(v)}"
            + (f"   | solo median {np.median(s_all):.3f} max {np.max(s_all):.3f}"
               if s_all is not None and len(s_all) else ""))

json.dump(res, open(f"{OUTD}/results/tahoe_noncoding_random_control.json", "w"),
          indent=2)
log("wrote results/tahoe_noncoding_random_control.json")
