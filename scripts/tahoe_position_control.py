"""Well position against drug: the layout of the atlas as a control.

Sample ids run in blocks of 96 per plate, so a well's offset inside its plate is recoverable.
The two vehicle wells sit at offsets 94 and 95 on thirteen plates (22 and 23 on plate 13), and
adagrasib sits at offset 93 on every plate, with extra wells at 81 on plates 7 to 9 and at 20
and 21 on plate 13. A chord fitted on offset-93 wells therefore sees the drug at a new position
only on plates 7 to 9 and 13. Trametinib sits at offset 34 on plates 1 to 3 and at 68 on
plates 10 to 12, the one survey drug with two positions.

A. Adagrasib, eleven lines (cache/adagrasib): fit on the plates whose only adagrasib well is
   offset 93 (1 to 6, 10 to 12, 14), score plate 13 (drug at 20 and 21 against vehicle at 22
   and 23) and plates 7 to 9 (a mix of 81 and 93). Then fit on plate 13 alone, cell split, to
   ask whether the drug separates within that plate at all.
B. Trametinib on SW480 (cache/mek_p123_101112): same position (fit two of plates 1 to 3, score
   the third) against new position (fit plates 1 to 3, score plates 10 to 12, and the reverse).
C. Trametinib on the eleven lines (cache/panel_triangle, once it exists): fit offset 34 (plates
   1 to 3), score offset 68 (plates 10 to 12), and the reverse.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_position_control.py
Out: results/tahoe_position_control.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import OUTD, SEEDS, Chord, balance_platewise, exact_perm, log, normalize  # noqa: E402
from tahoe_adagrasib_wide import build_panel, CDIR as ADIR  # noqa: E402

OUT = f"{OUTD}/results/tahoe_position_control.json"
P93_ONLY = {f"plate{i}" for i in (1, 2, 3, 4, 5, 6, 10, 11, 12, 14)}
MIXED = {"plate7", "plate8", "plate9"}
res = {"layout": {"vehicle_offsets": "94 and 95 on plates 1 to 12 and 14; 22 and 23 on plate 13",
                  "adagrasib_offsets": "93 on every plate; 81 on plates 7 to 9 (0.05, 0.5, 5.0 uM); 20 and 21 on plate 13",
                  "trametinib_offsets": "34 on plates 1 to 3; 68 on plates 10 to 12 (0.05, 0.5, 5.0 uM in that plate order)"}}


def dump():
    json.dump(res, open(OUT, "w"), indent=2)


def fit_score(Xn, y, plates, train_mask, test_mask, seeds=(0,)):
    """Fit on the balanced training cells, score the test cells; mean over seeds of the balance draw."""
    out = []
    for s in seeds:
        tr = np.where(train_mask)[0]
        Xb, yb, _ = balance_platewise(Xn[tr], y[tr], plates[tr], seed=s)
        ch = Chord(Xb, yb)
        te = np.where(test_mask)[0]
        out.append(ch.auc(Xn[te], y[te]))
    return float(np.mean(out))


def within(Xn, y, plates, mask):
    idx = np.where(mask)[0]
    Xb, yb, _ = balance_platewise(Xn[idx], y[idx], plates[idx])
    ct = []
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
        ct.append(Chord(Xb[itr], yb[itr]).auc(Xb[ite], yb[ite]))
    return float(np.mean(ct)), int(len(yb))


# ---- A ------------------------------------------------------------------------------------------
panel, _ = build_panel()
A = {}
for cl, (name, allele) in panel.items():
    X = sparse.load_npz(f"{ADIR}/{cl}_X.npz")
    if X.shape[0] < 100:
        continue
    z = np.load(f"{ADIR}/{cl}_meta.npz", allow_pickle=True); y = z["y"]; plates = z["plates"].astype(str)
    Xn = normalize(X)
    tr93 = np.isin(plates, list(P93_ONLY))
    row = {"kras": allele}
    row["fit93_score_plate13"] = round(fit_score(Xn, y, plates, tr93, plates == "plate13"), 4)
    row["fit93_score_plates7to9"] = round(fit_score(Xn, y, plates, tr93, np.isin(plates, list(MIXED))), 4)
    row["fit93_heldout_plate14_same_position"] = round(fit_score(Xn, y, plates, tr93 & (plates != "plate14"), plates == "plate14"), 4)
    w13, n13 = within(Xn, y, plates, plates == "plate13")
    row["within_plate13_cell_split"] = round(w13, 4); row["n_plate13_balanced"] = n13
    A[name] = row
    log(f"A {name} ({allele}): fit 93 -> plate13 {row['fit93_score_plate13']:.3f}, plates 7-9 {row['fit93_score_plates7to9']:.3f}, "
        f"plate14 same position {row['fit93_heldout_plate14_same_position']:.3f}; within plate13 {w13:.3f}")
    res["A_adagrasib"] = A; dump()
names = list(A); lab = [A[n]["kras"] == "G12C" for n in names]
for key in ("fit93_score_plate13", "fit93_score_plates7to9", "fit93_heldout_plate14_same_position", "within_plate13_cell_split"):
    gap, p, nperm = exact_perm([A[n][key] for n in names], lab)
    res.setdefault("A_allele_tests", {})[key] = {"gap_g12c_minus_other": gap, "p_one_sided": p, "n_permutations": nperm,
                                                  "g12c_all_above_half": bool(all(A[n][key] > 0.5 for n, l in zip(names, lab) if l)),
                                                  "other_all_below_half": bool(all(A[n][key] < 0.5 for n, l in zip(names, lab) if not l))}
dump(); log(f"A allele tests: {res['A_allele_tests']}")

# ---- B ------------------------------------------------------------------------------------------
M = f"{OUTD}/cache/mek_p123_101112"
z = np.load(f"{M}/meta.npz", allow_pickle=True); mdrug, mplates = z["drug"].astype(str), z["plates"].astype(str)
keep = np.isin(mdrug, ["Trametinib", "DMSO_TF"])
Xm = normalize(sparse.load_npz(f"{M}/X.npz")[np.where(keep)[0]]); y = (mdrug[keep] == "Trametinib").astype(np.int8); pl = mplates[keep]
low = np.isin(pl, ["plate1", "plate2", "plate3"]); high = np.isin(pl, ["plate10", "plate11", "plate12"])
B = {"same_position_lopo": {}, "fit_34_score_68": round(fit_score(Xm, y, pl, low, high), 4),
     "fit_68_score_34": round(fit_score(Xm, y, pl, high, low), 4)}
for p in ["plate1", "plate2", "plate3"]:
    B["same_position_lopo"][p] = round(fit_score(Xm, y, pl, low & (pl != p), pl == p), 4)
for p in ["plate10", "plate11", "plate12"]:
    B["same_position_lopo"][p] = round(fit_score(Xm, y, pl, high & (pl != p), pl == p), 4)
B["within_all_six_plates_cell_split"] = round(within(Xm, y, pl, np.ones(len(y), bool))[0], 4)
res["B_trametinib_sw480"] = B; dump()
log(f"B SW480 trametinib: same-position LOPO {B['same_position_lopo']}; 34->68 {B['fit_34_score_68']}, 68->34 {B['fit_68_score_34']}")
del Xm

# ---- C ------------------------------------------------------------------------------------------
T = f"{OUTD}/cache/panel_triangle"
if os.path.exists(f"{T}/panel.json"):
    C = {}
    for cl, (name, allele) in panel.items():
        f = f"{T}/{cl}__Trametinib_X.npz"
        if not os.path.exists(f) or not os.path.exists(f"{ADIR}/{cl}_meta.npz"):
            continue
        Xd = sparse.load_npz(f); pd_ = np.load(f"{T}/{cl}__Trametinib_meta.npz", allow_pickle=True)["plates"].astype(str)
        Xa = sparse.load_npz(f"{ADIR}/{cl}_X.npz"); za = np.load(f"{ADIR}/{cl}_meta.npz", allow_pickle=True)
        veh = np.where(za["y"] == 0)[0]
        X = sparse.vstack([Xa[veh], Xd]).tocsr(); y = np.r_[np.zeros(len(veh), np.int8), np.ones(Xd.shape[0], np.int8)]
        pl = np.concatenate([za["plates"].astype(str)[veh], pd_])
        if (y[np.isin(pl, ["plate1", "plate2", "plate3"])] == 1).sum() < 200 or (y[np.isin(pl, ["plate10", "plate11", "plate12"])] == 1).sum() < 200:
            log(f"C {name}: too few trametinib cells at one position"); continue
        Xn = normalize(X)
        low = np.isin(pl, ["plate1", "plate2", "plate3"]); high = np.isin(pl, ["plate10", "plate11", "plate12"])
        C[name] = {"kras": allele, "fit_34_score_68": round(fit_score(Xn, y, pl, low, high), 4),
                   "fit_68_score_34": round(fit_score(Xn, y, pl, high, low), 4),
                   "same_position_lopo_plate3": round(fit_score(Xn, y, pl, low & (pl != "plate3"), pl == "plate3"), 4),
                   "same_position_lopo_plate12": round(fit_score(Xn, y, pl, high & (pl != "plate12"), pl == "plate12"), 4),
                   "n_trametinib_low": int((y[low] == 1).sum()), "n_trametinib_high": int((y[high] == 1).sum())}
        log(f"C {name} ({allele}): 34->68 {C[name]['fit_34_score_68']:.3f}, 68->34 {C[name]['fit_68_score_34']:.3f}, "
            f"same-position {C[name]['same_position_lopo_plate3']:.3f}/{C[name]['same_position_lopo_plate12']:.3f}")
        res["C_trametinib_eleven_lines"] = C; dump()
else:
    log("C skipped: panel_triangle cache not present")
# ---- D. the survey drugs that also have a well on plate 13 -----------------------------------
# 332 of 379 drugs keep one offset across their plates, so the survey's leave-one-plate-out
# (tahoe_lopo.py part D) is a same-position test for them. About forty drugs have an extra well
# on plate 13 at another offset: fit on the regular plates, score the plate-13 well against the
# plate-13 vehicle wells.
S = f"{OUTD}/cache/survey_sw480"
z = np.load(f"{S}/meta.npz", allow_pickle=True); sdrug, splate = z["drug"].astype(str), z["plates"].astype(str)
Xs = normalize(sparse.load_npz(f"{S}/X.npz"))
ctrl = np.where(sdrug == "DMSO_TF")[0]
from tahoe_common import detected
feat = detected(Xs[ctrl])
lopo = {}
if os.path.exists(f"{OUTD}/results/tahoe_lopo.json"):
    lopo = {r["drug"]: r for r in json.load(open(f"{OUTD}/results/tahoe_lopo.json")).get("D_survey_leave_one_plate_out", {}).get("rows", [])}
rng = np.random.default_rng(0)
D = {}
for dr in sorted(set(sdrug) - {"DMSO_TF"}):
    pos = np.where(sdrug == dr)[0]
    on13 = pos[splate[pos] == "plate13"]; off13 = pos[splate[pos] != "plate13"]
    if len(on13) < 50 or len(set(splate[off13])) < 2 or len(off13) < 150:
        continue
    keep = [off13]
    for q in set(splate[off13]):
        cand = ctrl[splate[ctrl] == q]
        keep.append(rng.choice(cand, min(int((splate[off13] == q).sum()), len(cand)), replace=False))
    tr = np.concatenate(keep); ytr = (sdrug[tr] == dr).astype(np.int8)
    ch = Chord(Xs[tr], ytr, feat=feat)
    v13 = ctrl[splate[ctrl] == "plate13"]; v13 = rng.choice(v13, min(600, len(v13)), replace=False)
    tidx = np.concatenate([v13, on13]); yt = np.r_[np.zeros(len(v13), np.int8), np.ones(len(on13), np.int8)]
    D[dr] = {"n_plate13_drug_cells": int(len(on13)), "n_training_drug_cells": int(len(off13)),
             "cross_position_auc_plate13": round(ch.auc(Xs[tidx], yt), 4),
             "cross_position_single_auc": round(float(ch.single_auc_on(Xs[tidx], yt)), 4),
             "same_position_lopo_median": lopo.get(dr, {}).get("lopo_chord_median"),
             "cell_split_auc": lopo.get(dr, {}).get("cell_split_chord")}
    log(f"D {dr}: plate13 {D[dr]['cross_position_auc_plate13']:.3f} (same-position LOPO {D[dr]['same_position_lopo_median']}, cell split {D[dr]['cell_split_auc']})")
if D:
    x = np.array([v["cross_position_auc_plate13"] for v in D.values()])
    sp = np.array([v["same_position_lopo_median"] for v in D.values() if v["same_position_lopo_median"] is not None], float)
    res["D_survey_cross_position_plate13"] = {"n_drugs": len(D), "median_cross_position": round(float(np.median(x)), 4),
                                               "share_below_half": round(float((x < 0.5).mean()), 4), "share_above_0_6": round(float((x > 0.6).mean()), 4),
                                               "share_above_0_7": round(float((x > 0.7).mean()), 4),
                                               "median_same_position_lopo": round(float(np.median(sp)), 4) if len(sp) else None, "drugs": D}
    dump(); log(f"D SUMMARY: {dict((k, v) for k, v in res['D_survey_cross_position_plate13'].items() if k != 'drugs')}")
log("POSITION CONTROL COMPLETE")
