"""Four KRAS-directed drugs on one KRAS G12V line, and two MEK inhibitors.

Section 2.5 makes the allele argument ACROSS lines: a chord fitted on one G12C
line recognises adagrasib in other G12C lines and stays near chance in KRAS
mutants the drug cannot engage. The obvious objection is that lines differ in
more than their KRAS allele.

SW480 removes that objection, because it carries KRAS G12V and the atlas dosed
four KRAS-directed drugs on it that differ in whether they can act on that
allele at all:

  Adagrasib    covalent, G12C-selective. CANNOT engage G12V.
  RMC-6236     RAS(ON) multi-selective. CAN.
  BI-3406      SOS1 inhibitor, upstream of RAS nucleotide exchange.
  Lonafarnib   farnesyltransferase inhibitor, not KRAS-selective.

Same line, same plates, one allele, differing engagement. The prediction that
follows is testable within a single genetic background: RMC-6236 should
separate from vehicle more strongly than adagrasib does, and the adagrasib
signal in this line should be whatever a micromolar compound does to a cell
rather than target engagement.

Binimetinib against trametinib is the second question and a different one:
both hit MAP2K1 and MAP2K2, they share six plates, so can a chord tell two
drugs of one mechanism apart at all?

Protocol is the paper's, unchanged: plate-matched arms, three 60/40 stratified
splits, top 60 genes by univariate AUC chosen on the training cells only, an
L2 logistic regression fitted there, scored on the 40% that took no part in
either step.
"""
import json
import os

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CDIR = f"{OUTD}/cache/survey_sw480"
VIEW = f"{OUTD}/viewer"
CTRL = "DMSO_TF"
TOPK, SEEDS = 60, [0, 1, 2]

KRAS = ["Adagrasib", "RMC-6236", "BI-3406", "Lonafarnib"]
MEK = ["Binimetinib", "Trametinib"]
PAIRS = [("Adagrasib", "RMC-6236"), ("Binimetinib", "Trametinib"),
         ("Adagrasib", "BI-3406"), ("BI-3406", "RMC-6236")]

genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
z = np.load(f"{CDIR}/meta.npz", allow_pickle=True)
drug = z["drug"].astype(str)
plate = z["plates"].astype(str)
X = sparse.load_npz(f"{CDIR}/X.npz").tocsr()
rng = np.random.default_rng(0)
print(f"{X.shape[0]:,} cells, {len(set(drug)):,} drugs, {len(genes):,} genes")


def norm(M):
    c = np.asarray(M.sum(axis=1)).ravel()
    c[c == 0] = 1
    Y = sparse.diags(1e4 / c) @ M
    Y.data = np.log1p(Y.data)
    return Y.tocsc()


def arms(a, b):
    """Plate-matched cells for two arms. Returns None if they share no plate."""
    ia_all, ib_all = np.where(drug == a)[0], np.where(drug == b)[0]
    shared = sorted(set(plate[ia_all]) & set(plate[ib_all]))
    if not shared:
        return None
    ia, ib = [], []
    for p in shared:
        wa = ia_all[plate[ia_all] == p]
        wb = ib_all[plate[ib_all] == p]
        k = min(len(wa), len(wb))
        ia.append(rng.choice(wa, k, replace=False))
        ib.append(rng.choice(wb, k, replace=False))
    return np.concatenate(ia), np.concatenate(ib), shared


def chord(a, b):
    got = arms(a, b)
    if got is None:
        return {"a": a, "b": b, "skipped": "no shared plate"}
    ia, ib, shared = got
    idx = np.concatenate([ib, ia])
    y = np.r_[np.zeros(len(ib), int), np.ones(len(ia), int)]
    Xn = norm(X[idx])
    aucs, singles, members = [], [], []
    for s in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                                  stratify=y, random_state=s)
        Xtr = Xn[tr]
        n1, n0 = int(y[tr].sum()), int(len(tr) - y[tr].sum())
        # univariate AUC on training cells only, via rank sums with average ranks
        from scipy.stats import rankdata
        A = np.asarray(Xtr.todense())
        r = rankdata(A, axis=0)
        u = r[y[tr] == 1].sum(0) - n1 * (n1 + 1) / 2.0
        ua = u / (n1 * n0)
        top = np.argsort(-np.abs(ua - 0.5))[:TOPK]
        best = int(top[0])
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=1.0))
        m.fit(np.asarray(Xn[tr][:, top].todense()), y[tr])
        p = m.predict_proba(np.asarray(Xn[te][:, top].todense()))[:, 1]
        aucs.append(roc_auc_score(y[te], p))
        sv = np.asarray(Xn[te][:, [best]].todense()).ravel()
        singles.append(max(roc_auc_score(y[te], sv), 1 - roc_auc_score(y[te], sv)))
        members.append([genes[j] for j in top])
    return {"a": a, "b": b, "n_per_arm": int(len(ia)),
            "shared_plates": shared,
            "chord_auc": round(float(np.mean(aucs)), 4),
            "chord_sd": round(float(np.std(aucs)), 4),
            "best_single_auc": round(float(np.mean(singles)), 4),
            "members_seed0": members[0][:20]}


res = {"line": "CVCL_0546 (SW480), KRAS G12V", "topK": TOPK,
       "protocol": "plate-matched arms; 3 x 60/40 stratified; genes and weights "
                   "from the training 60% only; AUC on the other 40%",
       "vs_vehicle": [], "drug_vs_drug": []}

print(f"\n{'contrast':34s} {'n/arm':>6s} {'chord':>7s} {'best single':>12s}")
for d in KRAS + MEK:
    r = chord(d, CTRL)
    res["vs_vehicle"].append(r)
    if "skipped" in r:
        print(f"{d + ' vs DMSO':34s}  {r['skipped']}")
    else:
        print(f"{d + ' vs DMSO':34s} {r['n_per_arm']:6d} {r['chord_auc']:7.3f} "
              f"{r['best_single_auc']:12.3f}")
print()
for a, b in PAIRS:
    r = chord(a, b)
    res["drug_vs_drug"].append(r)
    if "skipped" in r:
        print(f"{a + ' vs ' + b:34s}  {r['skipped']}")
    else:
        print(f"{a + ' vs ' + b:34s} {r['n_per_arm']:6d} {r['chord_auc']:7.3f} "
              f"{r['best_single_auc']:12.3f}")

json.dump(res, open(f"{OUTD}/results/tahoe_kras_within_line.json", "w"), indent=2)
print("\nwrote results/tahoe_kras_within_line.json")

# viewer payloads for the two headline pairs, on the shared arrangement
try:
    from bioask import genes as bg
    from pydeepmapper.viewer import build
    perm = np.load(f"{OUTD}/bortezomib_perm.npy")
    if perm.shape[0] != len(genes):
        raise ValueError(f"arrangement is {perm.shape[0]} for {len(genes)} genes")
    cls = bg.classify(list(genes))
    GC = {k: v for k, v in (("non-coding", cls["noncoding"]),
                            ("protein-coding", cls["coding"]),
                            ("pseudogene", cls["pseudogene"]),
                            ("unnamed", cls["unknown"] + cls["other"])) if v}
    ANN = {}
    for s in genes:
        q = bg.lookup(s)
        if q["name"] or q["ensembl"]:
            ANN[s] = {"name": q["name"], "type": q["locus_type"],
                      **({"ensembl": q["ensembl"]} if q["ensembl"] else {})}
    for a, b in [("Adagrasib", "RMC-6236"), ("Binimetinib", "Trametinib")]:
        got = arms(a, b)
        if got is None:
            continue
        ia, ib, shared = got
        idx = np.concatenate([ib, ia])
        y = np.r_[np.zeros(len(ib), int), np.ones(len(ia), int)]
        sh = rng.permutation(len(y))          # never hand block-ordered rows on
        Xn = norm(X[idx])[sh]
        tag = f"{a.lower()}_vs_{b.lower().replace('-', '')}"
        build(Xn, y[sh], feature_names=list(genes), perm=perm,
              out_html=f"{VIEW}/_t.html",
              payload_json=f"{VIEW}/{tag}_payload.json",
              class_names=(b, a), n_frames=24, pair_by="similarity",
              annotations=ANN, gene_classes=GC,
              title=f"DeepViewer: {a} vs {b}, SW480 (KRAS G12V), "
                    f"{len(shared)} shared plates")
        os.remove(f"{VIEW}/_t.html")
        print(f"payload: {tag}_payload.json  ({len(ia)} per arm)")
except Exception as e:
    print(f"payloads skipped: {type(e).__name__}: {e}")
