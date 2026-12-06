"""Build DeepViewer payloads for several contrasts on one cell line.

One drug against vehicle answers "what did this drug do". Two drugs against
each other answers a different and harder question: is the response specific,
or is most of it the generic thing a micromolar compound does to a cell? The
adagrasib work already showed that every line separates drug from vehicle
whether or not the drug can engage its target, which makes drug-versus-drug
the more discriminating comparison and the one worth looking at.

Two pairs are built deliberately. Fedratinib against tofacitinib is the hard
case: both inhibit JAK, so a chord that separates them is separating two drugs
of one mechanism. Dexamethasone against fedratinib is the easy case, two
unrelated mechanisms, and it exists to show the hard case is hard rather than
the method being blind.

EVERY PAYLOAD USES THE SAME ARRANGEMENT. That is the point of building them
together: a pixel is the same gene in every file, so flipping between
contrasts in the viewer shows what moves and what does not. A fresh
permutation per contrast would make them incomparable by eye for no benefit.
"""
import json
import os

import numpy as np
from scipy import sparse

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CACHE = f"{OUTD}/cache"
VIEW = f"{OUTD}/viewer"
LINE = "CVCL_0546"          # SW480
CAP = 4000                  # cells per side; keeps payloads a sane size

CONTRASTS = [
    ("dexamethasone_vs_dmso", "Dexamethasone", None),
    ("fedratinib_vs_dmso", "Fedratinib (hydrochloride hydrate)", None),
    ("tofacitinib_vs_dmso", "Tofacitinib", None),
    # the hard pair: same mechanism
    ("fedratinib_vs_tofacitinib", "Fedratinib (hydrochloride hydrate)", "Tofacitinib"),
    # the easy pair, as the contrast that shows the hard one is hard
    ("dexamethasone_vs_fedratinib", "Dexamethasone", "Fedratinib (hydrochloride hydrate)"),
]

rng = np.random.default_rng(0)
os.makedirs(VIEW, exist_ok=True)

zi = np.load(f"{CACHE}/{LINE}_immune_meta.npz", allow_pickle=True)
Xi = sparse.load_npz(f"{CACHE}/{LINE}_immune_X.npz").tocsr()
drug = zi["drug"].astype(str)
plate_i = zi["plates"].astype(str)
genes = zi["genes"].astype(str)

zd = np.load(f"{CACHE}/dmso_atlas/meta.npz", allow_pickle=True)
line = zd["line"].astype(str)
dmso_rows = np.where(line == LINE)[0]
Xd = sparse.load_npz(f"{CACHE}/dmso_atlas/X.npz").tocsr()[dmso_rows]
print(f"{Xi.shape[0]:,} drug cells, {len(dmso_rows):,} DMSO cells for {LINE}, "
      f"{len(genes):,} genes")

perm = np.load(f"{OUTD}/bortezomib_perm.npy")
assert perm.shape[0] == len(genes), "the arrangement does not match this vocabulary"

from bioask import genes as bg                       # noqa: E402
from pydeepmapper.viewer import build                # noqa: E402

cls = bg.classify(list(genes))
GC = {k: v for k, v in (("non-coding", cls["noncoding"]),
                        ("protein-coding", cls["coding"]),
                        ("pseudogene", cls["pseudogene"]),
                        ("unnamed", cls["unknown"] + cls["other"])) if v}
ANN = {}
for s in genes:
    r = bg.lookup(s)
    if r["name"] or r["ensembl"]:
        ANN[s] = {"name": r["name"], "type": r["locus_type"],
                  **({"ensembl": r["ensembl"]} if r["ensembl"] else {})}


def side(name):
    """Rows and plate labels for one arm. None means the vehicle arm."""
    if name is None:
        return Xd, np.array(["dmso"] * Xd.shape[0])
    m = drug == name
    return Xi[m], plate_i[m]


def balanced(Xa, pa, Xb, pb):
    """Match plate for plate where both arms share a plate, else sample flat.

    The vehicle arm carries no plate label in this cache, so a drug-vs-vehicle
    contrast falls back to a flat draw and the payload records that it did.
    """
    shared = sorted(set(pa) & set(pb))
    if shared:
        ia, ib = [], []
        for p in shared:
            wa, wb = np.where(pa == p)[0], np.where(pb == p)[0]
            k = min(len(wa), len(wb))
            ia.append(rng.choice(wa, k, replace=False))
            ib.append(rng.choice(wb, k, replace=False))
        ia, ib = np.concatenate(ia), np.concatenate(ib)
        how = "plate-matched"
    else:
        k = min(Xa.shape[0], Xb.shape[0])
        ia = rng.choice(Xa.shape[0], k, replace=False)
        ib = rng.choice(Xb.shape[0], k, replace=False)
        how = "flat draw, no shared plate labels"
    if len(ia) > CAP:
        s = rng.choice(len(ia), CAP, replace=False)
        ia, ib = ia[s], ib[s]
    return Xa[ia], Xb[ib], how


index = []
for tag, a_name, b_name in CONTRASTS:
    Xa, pa = side(a_name)
    Xb, pb = side(b_name)
    if Xa.shape[0] < 200 or Xb.shape[0] < 200:
        print(f"skip {tag}: {Xa.shape[0]} vs {Xb.shape[0]} cells")
        continue
    A, B, how = balanced(Xa, pa, Xb, pb)
    X = sparse.vstack([B, A]).tocsr()                # class 0 = the reference arm
    y = np.r_[np.zeros(B.shape[0], int), np.ones(A.shape[0], int)]
    # Shuffle. The AUC is order-invariant now, but nothing downstream should
    # depend on the classes arriving in blocks, and a frame sampler that draws
    # by index would otherwise take its cells from one end of each arm.
    sh = rng.permutation(X.shape[0])
    X, y = X[sh], y[sh]
    tot = np.asarray(X.sum(axis=1)).ravel()
    tot[tot == 0] = 1
    Xn = sparse.diags(1e4 / tot) @ X
    Xn.data = np.log1p(Xn.data)
    a_lab = "DMSO control" if a_name is None else a_name.split(" (")[0]
    b_lab = "DMSO control" if b_name is None else b_name.split(" (")[0]
    # A drug-vs-drug contrast whose arms share no plate has drug aliased with
    # batch, and no analysis downstream can separate them. Say so in the title,
    # because a payload travels away from this script.
    confound = None
    if b_name is not None and how.startswith("flat"):
        confound = (f"{a_lab} and {b_lab} share no plate, so drug is aliased "
                    f"with batch and any separation is both at once")
    elif b_name is None:
        confound = ("the vehicle cache carries no plate labels, so this is not "
                    "plate-matched, unlike the contrasts in the paper")
    out = f"{VIEW}/{tag}_payload.json"
    title = f"DeepViewer: {a_lab} vs {b_lab}, SW480"
    if confound and b_name is not None:
        title += "  [CONFOUNDED: no shared plate]"
    build(Xn, y, feature_names=list(genes), perm=perm,
          out_html=f"{VIEW}/_tmp_{tag}.html", payload_json=out,
          class_names=(b_lab, a_lab), n_frames=24, pair_by="similarity",
          annotations=ANN, gene_classes=GC, title=title)
    os.remove(f"{VIEW}/_tmp_{tag}.html")
    index.append({"tag": tag, "file": os.path.basename(out),
                  "class_0": b_lab, "class_1": a_lab,
                  "n_per_side": int(A.shape[0]), "balancing": how,
                  "confound": confound,
                  "interpretable": confound is None or b_name is None})
    print(f"{tag:32s} {A.shape[0]:>5,} per side  ({how})"
          + (f"\n    WARNING: {confound}" if confound else ""))

json.dump({"line": LINE, "arrangement": "shared with the bortezomib payload, so "
           "a pixel is the same gene in every file",
           "contrasts": index}, open(f"{VIEW}/contrasts_index.json", "w"), indent=2)
print("\nwrote contrasts_index.json")
