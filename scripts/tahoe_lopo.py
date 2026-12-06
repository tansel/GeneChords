"""C-C3: grouped splits. Does a chord survive on plates and wells it never saw?

Every contrast so far split cells, so cells from one well sat on both sides of the split and
the replicate-well floor (Methods 4.3) bounds what that can claim. Adagrasib occupies a well on
every one of the fourteen plates, which makes it the one drug where the question can be put
directly. Four parts, each written to the record as it finishes:

A. Adagrasib, leave-one-plate-out, eleven lines (cache/adagrasib). Fit on the other plates'
   drug and vehicle cells (plate-balanced), score the held-out plate's drug cells against its
   own vehicle cells. A chord that holds is reading what independent wells share.
B. Vehicle against vehicle across plates (cache/well_effect, SW480). Fit the two vehicle wells
   of plate i by the survey protocol, apply to the two vehicle wells of plate j. The folded
   AUC says how much well structure travels between plates; the within-plate held-out value
   is the floor of Methods 4.3.
C. Adagrasib on SW480, leave-one-well-out (cache/well_effect holds the well id): train on the
   other plates, score each adagrasib well against its own plate's vehicle.
D. The survey on SW480, leave-one-plate-out for every drug with cells on three or more plates
   (cache/survey_sw480): fit on the other plates, score the held-out plate's drug cells against
   that plate's vehicle, chord and best single gene.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_lopo.py
Out: results/tahoe_lopo.json
"""
from __future__ import annotations
import json, sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import (OUTD, TOPK, Chord, balance_platewise, detected, log, normalize, single_auc)  # noqa: E402
from tahoe_adagrasib_wide import build_panel, CDIR as ADIR  # noqa: E402

OUT = f"{OUTD}/results/tahoe_lopo.json"
MIN_TEST = 50
res = {"protocol": "see module docstring; chord = top-60 by folded train AUC among genes detected in >=1% of "
                   "training cells, L2 logistic regression on standardised members; AUC signed, drug = 1"}


def dump():
    json.dump(res, open(OUT, "w"), indent=2)


# ---- A. adagrasib leave-one-plate-out ----------------------------------------------------------
panel, _ = build_panel()
wide = json.load(open(f"{OUTD}/results/tahoe_adagrasib_g12c_panel_wide.json"))["lines"]
A = {}
for cl, (name, allele) in panel.items():
    X = sparse.load_npz(f"{ADIR}/{cl}_X.npz")
    if X.shape[0] < 100:
        continue
    z = np.load(f"{ADIR}/{cl}_meta.npz", allow_pickle=True); y = z["y"]; plates = z["plates"].astype(str)
    Xn = normalize(X)
    folds = []
    for p in sorted(set(plates)):
        te = plates == p
        if (y[te] == 1).sum() < MIN_TEST or (y[te] == 0).sum() < MIN_TEST:
            continue
        tr = np.where(~te)[0]
        Xb, yb, _ = balance_platewise(Xn[tr], y[tr], plates[tr])
        ch = Chord(Xb, yb)
        a = ch.auc(Xn[np.where(te)[0]], y[te]); s = ch.single_auc_on(Xn[np.where(te)[0]], y[te])
        folds.append({"held_out_plate": p, "n_drug": int((y[te] == 1).sum()), "n_vehicle": int((y[te] == 0).sum()),
                      "chord_auc": round(a, 4), "best_single_auc": round(float(s), 4)})
    aucs = [f["chord_auc"] for f in folds]
    A[name] = {"kras": allele, "n_plates_tested": len(folds), "median_auc": round(float(np.median(aucs)), 4),
               "min_auc": round(float(min(aucs)), 4), "max_auc": round(float(max(aucs)), 4),
               "mean_auc": round(float(np.mean(aucs)), 4),
               "cell_split_auc_table4": wide.get(name, {}).get("chord_auc", {}).get("mean"), "folds": folds}
    log(f"A {name} ({allele}): LOPO median {np.median(aucs):.3f} ({min(aucs):.3f} to {max(aucs):.3f}) over {len(folds)} plates; "
        f"cell-split {A[name]['cell_split_auc_table4']}")
    res["A_adagrasib_leave_one_plate_out"] = A; dump()
g = [v["median_auc"] for v in A.values() if v["kras"] == "G12C"]; o = [v["median_auc"] for v in A.values() if v["kras"] != "G12C"]
res["A_summary"] = {"g12c_median_of_medians": round(float(np.median(g)), 4), "other_median_of_medians": round(float(np.median(o)), 4),
                    "g12c_range": [round(min(g), 4), round(max(g), 4)], "other_range": [round(min(o), 4), round(max(o), 4)],
                    "every_fold_above_half": bool(all(f["chord_auc"] > 0.5 for v in A.values() for f in v["folds"]))}
dump(); log(f"A SUMMARY: G12C LOPO medians {res['A_summary']['g12c_range']}, other {res['A_summary']['other_range']}")

# ---- B and C from the well-effect cache ---------------------------------------------------------
W = f"{OUTD}/cache/well_effect"
z = np.load(f"{W}/meta.npz", allow_pickle=True)
wdrug, wplate, wsamp = (z[k].astype(str) for k in ("drug", "plate", "sample"))
Xw = sparse.load_npz(f"{W}/X.npz").tocsr()
rng = np.random.default_rng(0)
K = 600
veh_wells = {}
for p in sorted(set(wplate[wdrug == "DMSO_TF"])):
    ss = sorted(set(wsamp[(wdrug == "DMSO_TF") & (wplate == p)]))
    if len(ss) < 2:
        continue
    ia = np.where((wdrug == "DMSO_TF") & (wplate == p) & (wsamp == ss[0]))[0]
    ib = np.where((wdrug == "DMSO_TF") & (wplate == p) & (wsamp == ss[1]))[0]
    if min(len(ia), len(ib)) < K:
        continue
    veh_wells[p] = (rng.choice(ia, K, replace=False), rng.choice(ib, K, replace=False))
log(f"B: {len(veh_wells)} plates with two vehicle wells of >= {K} cells")
fits, B_rows = {}, []
for p, (ia, ib) in veh_wells.items():
    idx = np.concatenate([ib, ia]); y = np.r_[np.zeros(K, np.int8), np.ones(K, np.int8)]
    Xn = normalize(Xw[idx])
    tr, te = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=0)
    ch_split = Chord(Xn[tr], y[tr]); within = ch_split.auc(Xn[te], y[te])
    fits[p] = (Chord(Xn, y), within)   # full-pair fit for the cross-plate test
for i, (chi, within_i) in fits.items():
    for j, (ia, ib) in veh_wells.items():
        if i == j:
            continue
        idx = np.concatenate([ib, ia]); y = np.r_[np.zeros(K, np.int8), np.ones(K, np.int8)]
        a = chi.auc(normalize(Xw[idx]), y)
        B_rows.append({"fit_plate": i, "test_plate": j, "auc_signed": round(a, 4), "auc_folded": round(max(a, 1 - a), 4)})
    log(f"B fit {i}: within-plate held-out {within_i:.3f}; cross-plate folded median "
        f"{np.median([r['auc_folded'] for r in B_rows if r['fit_plate'] == i]):.3f}")
fold = [r["auc_folded"] for r in B_rows]
res["B_vehicle_chord_across_plates"] = {
    "n_fits": len(fits), "n_cross_tests": len(B_rows),
    "within_plate_heldout_median": round(float(np.median([w for _, w in fits.values()])), 4),
    "cross_plate_folded_median": round(float(np.median(fold)), 4), "cross_plate_folded_q25": round(float(np.quantile(fold, .25)), 4),
    "cross_plate_folded_q75": round(float(np.quantile(fold, .75)), 4), "cross_plate_folded_max": round(float(max(fold)), 4),
    "note": "signed values are arbitrary because which vehicle well is 'A' on the test plate is arbitrary; "
            "the folded value measures how much well structure travels; 0.5 is nothing", "rows": B_rows}
dump(); log(f"B SUMMARY: within-plate {res['B_vehicle_chord_across_plates']['within_plate_heldout_median']}, "
            f"cross-plate folded median {res['B_vehicle_chord_across_plates']['cross_plate_folded_median']}")

ada = np.where(wdrug == "Adagrasib")[0]; veh = np.where(wdrug == "DMSO_TF")[0]
wells = sorted(set(wsamp[ada]))
log(f"C: {len(ada)} SW480 adagrasib cells in {len(wells)} wells")
C_rows = []
CAP_TR = 8000
for w in wells:
    te_d = ada[wsamp[ada] == w]; p = wplate[te_d[0]]
    te_v = veh[wplate[veh] == p]
    if len(te_d) < MIN_TEST:
        continue
    tr_d = ada[wplate[ada] != p]; tr_v = veh[wplate[veh] != p]
    tr_d = rng.choice(tr_d, min(CAP_TR, len(tr_d)), replace=False); tr_v = rng.choice(tr_v, min(CAP_TR, len(tr_v)), replace=False)
    idx = np.concatenate([tr_v, tr_d]); y = np.r_[np.zeros(len(tr_v), np.int8), np.ones(len(tr_d), np.int8)]
    Xb, yb, _ = balance_platewise(normalize(Xw[idx]), y, wplate[idx])
    ch = Chord(Xb, yb)
    tidx = np.concatenate([te_v, te_d]); yt = np.r_[np.zeros(len(te_v), np.int8), np.ones(len(te_d), np.int8)]
    Xt = normalize(Xw[tidx])
    a = ch.auc(Xt, yt); s = ch.single_auc_on(Xt, yt)
    C_rows.append({"well": w, "plate": p, "n_drug": int(len(te_d)), "n_vehicle": int(len(te_v)),
                   "chord_auc": round(a, 4), "best_single_auc": round(float(s), 4)})
    log(f"C well {w} ({p}): chord {a:.3f} single {s:.3f} on {len(te_d)} drug cells")
ca = [r["chord_auc"] for r in C_rows]
res["C_adagrasib_sw480_leave_one_well_out"] = {"n_wells": len(C_rows), "median_auc": round(float(np.median(ca)), 4),
                                               "min_auc": round(float(min(ca)), 4), "max_auc": round(float(max(ca)), 4),
                                               "cell_split_auc_table4": wide.get("SW480", {}).get("chord_auc", {}).get("mean"), "wells": C_rows}
dump(); log(f"C SUMMARY: {len(C_rows)} wells, median {np.median(ca):.3f} ({min(ca):.3f} to {max(ca):.3f})")
del Xw

# ---- D. survey leave-one-plate-out --------------------------------------------------------------
S = f"{OUTD}/cache/survey_sw480"
z = np.load(f"{S}/meta.npz", allow_pickle=True); sdrug, splate = z["drug"].astype(str), z["plates"].astype(str)
Xs = normalize(sparse.load_npz(f"{S}/X.npz"))
ctrl = np.where(sdrug == "DMSO_TF")[0]
feat = detected(Xs[ctrl])
survey = pd.read_csv(f"{OUTD}/results/tahoe_chord_survey_SW480.csv").set_index("drug")
log(f"D: {len(ctrl)} vehicle cells, {len(feat)} features; {survey.shape[0]} drugs in the survey record")
D_rows = []
for i, dr in enumerate(sorted(set(sdrug) - {"DMSO_TF"})):
    pos = np.where(sdrug == dr)[0]
    pl = sorted(set(splate[pos]))
    if len(pl) < 3 or dr not in survey.index:
        continue
    folds = []
    for p in pl:
        te_d = pos[splate[pos] == p]
        if len(te_d) < MIN_TEST:
            continue
        te_v = ctrl[splate[ctrl] == p]; te_v = rng.choice(te_v, min(600, len(te_v)), replace=False)
        tr_d = pos[splate[pos] != p]
        keep = [tr_d]
        for q in set(splate[tr_d]):
            cand = ctrl[splate[ctrl] == q]
            keep.append(rng.choice(cand, min(int((splate[tr_d] == q).sum()), len(cand)), replace=False))
        tr = np.concatenate(keep); ytr = (sdrug[tr] == dr).astype(np.int8)
        ch = Chord(Xs[tr], ytr, feat=feat)
        tidx = np.concatenate([te_v, te_d]); yt = np.r_[np.zeros(len(te_v), np.int8), np.ones(len(te_d), np.int8)]
        folds.append({"plate": p, "n_drug": int(len(te_d)), "chord_auc": round(ch.auc(Xs[tidx], yt), 4),
                      "best_single_auc": round(float(ch.single_auc_on(Xs[tidx], yt)), 4)})
    if not folds:
        continue
    ca = [f["chord_auc"] for f in folds]; sa = [f["best_single_auc"] for f in folds]
    D_rows.append({"drug": dr, "n_plates": len(folds), "lopo_chord_median": round(float(np.median(ca)), 4),
                   "lopo_chord_min": round(float(min(ca)), 4), "lopo_single_median": round(float(np.median(sa)), 4),
                   "cell_split_chord": float(survey.loc[dr, "chord_auc"]), "cell_split_single": float(survey.loc[dr, "best_single_auc"]),
                   "folds": folds})
    if i % 40 == 0:
        log(f"D {i}: {dr} LOPO chord median {np.median(ca):.3f} (cell split {survey.loc[dr, 'chord_auc']:.3f})")
    res["D_survey_leave_one_plate_out"] = {"rows": D_rows}; dump()
lm = np.array([r["lopo_chord_median"] for r in D_rows]); cs = np.array([r["cell_split_chord"] for r in D_rows])
ls = np.array([r["lopo_single_median"] for r in D_rows])
res["D_summary"] = {"n_drugs": len(D_rows), "lopo_chord_median": round(float(np.median(lm)), 4),
                    "cell_split_chord_median": round(float(np.median(cs)), 4), "median_drop": round(float(np.median(cs - lm)), 4),
                    "share_lopo_above_0_5": round(float((lm > 0.5).mean()), 4), "share_lopo_above_0_6": round(float((lm > 0.6).mean()), 4),
                    "share_lopo_above_vehicle_cross_plate_median": round(float((lm > res["B_vehicle_chord_across_plates"]["cross_plate_folded_median"]).mean()), 4),
                    "share_chord_above_single_lopo": round(float((lm > ls).mean()), 4),
                    "spearman_lopo_vs_cell_split": round(float(pd.Series(lm).corr(pd.Series(cs), method="spearman")), 4)}
dump(); log(f"D SUMMARY: {res['D_summary']}"); log("LOPO COMPLETE")
