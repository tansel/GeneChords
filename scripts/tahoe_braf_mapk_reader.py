"""Read the RAF-inhibitor contrasts with a MAPK-shutdown chord and with the MPAS gene list.

The plain transfer of a V600E-fitted chord does not split V600E from wild-type lines
(tahoe_braf_v600e_panel.json), and the well-position signature shared with the vehicle wells
can carry a transfer at about 0.8 on its own. A reader fitted elsewhere removes that: the
trametinib chord fitted on HOP62 (MEK inhibition, plates 1 to 3 and 10 to 12) and the MPAS
ten-gene list read as a signed mean of z-scores (MAPK output down = drug) are applied to every
RAF-inhibitor contrast of the BRAF panel. V600E lines should score above wild-type lines, and
paradoxical activation in the KRAS-mutant wild-type lines would put them below 0.5 on MPAS.
The same two readers on the adagrasib panel are the positive control.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_braf_mapk_reader.py
Out: results/tahoe_braf_mapk_reader.json
"""
from __future__ import annotations
import json, sys
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import OUTD, SEEDS, Chord, exact_perm, load_panel_contrast, log, normalize, balance_platewise  # noqa: E402
from tahoe_adagrasib_wide import build_panel, CDIR as ADIR  # noqa: E402
from tahoe_decompose_adagrasib import MAPK_PANEL  # noqa: E402

B = f"{OUTD}/cache/panel_braf"; T = f"{OUTD}/cache/panel_triangle"
OUT = f"{OUTD}/results/tahoe_braf_mapk_reader.json"
genes = np.load(f"{ADIR}/genes.npy", allow_pickle=True).astype(str); gi = {g: i for i, g in enumerate(genes)}
mpas = np.array([gi[g] for g in MAPK_PANEL if g in gi])
log(f"MPAS genes present: {[g for g in MAPK_PANEL if g in gi]}")


def mpas_auc(Xb, yb):
    Xd = np.asarray(Xb[:, mpas].todense()); sd = Xd.std(0); sd[sd == 0] = 1
    z = (Xd - Xd.mean(0)) / sd
    return float(roc_auc_score(yb, -z.mean(1)))   # MAPK output down scores as drug


# trametinib chord on HOP62, three fits
panel, hop62 = build_panel()
Xa = sparse.load_npz(f"{ADIR}/{hop62}_X.npz"); za = np.load(f"{ADIR}/{hop62}_meta.npz", allow_pickle=True)
veh = np.where(za["y"] == 0)[0]
Xt, yt = load_panel_contrast(T, hop62, "Trametinib", veh_X=Xa[veh], veh_plates=za["plates"].astype(str)[veh])
tram = []
for s in SEEDS:
    itr, ite = train_test_split(np.arange(len(yt)), test_size=0.4, stratify=yt, random_state=s)
    tram.append(Chord(Xt[itr], yt[itr]))
log("trametinib chord fitted")

res = {"readers": ["trametinib chord fitted on HOP62 (mean of three fits), signed AUC drug = 1",
                   "MPAS ten-gene signed mean of z-scores, MAPK output down = drug"], "braf": {}, "adagrasib": {}}
spec = json.load(open(f"{B}/panel.json")); ids = spec["ids"]; group = {n: g for g, ns in spec["groups"].items() for n in ns}
for d in ["Vemurafenib", "Dabrafenib", "Encorafenib"]:
    rows = {}
    for n, cl in ids.items():
        try:
            Xb, yb = load_panel_contrast(B, cl, d)
        except FileNotFoundError:
            continue
        if yb.sum() < 300:
            continue
        rows[n] = {"braf": group[n], "trametinib_chord_auc": round(float(np.mean([c.auc(Xb, yb) for c in tram])), 4),
                   "mpas_signed_auc": round(mpas_auc(Xb, yb), 4)}
    for key in ("trametinib_chord_auc", "mpas_signed_auc"):
        names = list(rows); lab = [rows[n]["braf"] == "V600E" for n in names]
        gap, p, nperm = exact_perm([rows[n][key] for n in names], lab)
        res["braf"][f"{d}__{key}"] = {"gap_v600e_minus_wt": gap, "p_one_sided": p, "n_permutations": nperm,
                                      "v600e": {n: rows[n][key] for n in names if rows[n]["braf"] == "V600E"},
                                      "wt": {n: rows[n][key] for n in names if rows[n]["braf"] != "V600E"}}
        log(f"{d} {key}: gap {gap} p {p}; V600E {res['braf'][f'{d}__{key}']['v600e']} wt {res['braf'][f'{d}__{key}']['wt']}")
    res["braf"][d] = rows
    json.dump(res, open(OUT, "w"), indent=2)
rows = {}
for cl, (n, allele) in panel.items():
    X = sparse.load_npz(f"{ADIR}/{cl}_X.npz")
    if X.shape[0] < 100:
        continue
    z = np.load(f"{ADIR}/{cl}_meta.npz", allow_pickle=True)
    Xb, yb, _ = balance_platewise(normalize(X), z["y"], z["plates"]); Xb = Xb.tocsc()
    rows[n] = {"kras": allele, "trametinib_chord_auc": round(float(np.mean([c.auc(Xb, yb) for c in tram])), 4),
               "mpas_signed_auc": round(mpas_auc(Xb, yb), 4)}
for key in ("trametinib_chord_auc", "mpas_signed_auc"):
    names = list(rows); lab = [rows[n]["kras"] == "G12C" for n in names]
    gap, p, nperm = exact_perm([rows[n][key] for n in names], lab)
    res["adagrasib"][key] = {"gap_g12c_minus_other": gap, "p_one_sided": p, "n_permutations": nperm,
                             "g12c": {n: rows[n][key] for n in names if rows[n]["kras"] == "G12C"},
                             "other": {n: rows[n][key] for n in names if rows[n]["kras"] != "G12C"}}
    log(f"adagrasib {key}: gap {gap} p {p}")
res["adagrasib"]["lines"] = rows
json.dump(res, open(OUT, "w"), indent=2); log("MAPK READER COMPLETE")
