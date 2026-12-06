"""C-B1 and C-B5: the adagrasib allele panel with signed transfer, per-seed fits, saved members
and directions, abundance-matched nulls, a label permutation and bootstrap intervals.

tahoe_adagrasib_wide.py kept one reference fit (HOP62, seed 0) and stored every transfer AUC
folded as max(a, 1 - a), so a chord that ran backwards in a target line was printed above
chance. Here, for each of three splits of the reference line, the top-60 chord is fitted on the
training 60% and applied to every other panel line with its sign kept: the AUC is of the fitted
decision function with the drug as the positive class, so a value below 0.5 means the chord
reads the wrong way there. Beside it: the chord read as a plain signed mean of z-scores
(directions from the reference training split, z within the target line, no weights), the
minority fraction f, twenty random and twenty abundance-matched 60-gene sets drawn in the
reference line and read the same signed way on each target, the Table 13 decomposition arms
(rank bands, random 60, curated MAPK panel) with signed transfer, a within-line chord AUC per
line, an exact permutation of the G12C label over the scored lines, and a 200-draw cell
bootstrap interval on each seed-0 transfer AUC. Members, coefficients and directions of every
reference fit are saved for the pydeepmapper chords module.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_adagrasib_signed.py
Out: results/tahoe_adagrasib_signed.json, results/tahoe_adagrasib_signed_members.json
"""
from __future__ import annotations
import itertools, json, sys, time
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_adagrasib_wide import (build_panel, normalize, balance_platewise, mass_auc,  # noqa: E402
                                  single_auc, CDIR, OUTD, TOPK, SEEDS)
from tahoe_decompose_adagrasib import MAPK_PANEL  # noqa: E402

N_NULL, N_BINS, DET, N_BOOT = 20, 20, 0.01, 200
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)


def zscore(Xd):
    sd = Xd.std(0); sd[sd == 0] = 1.0
    return (Xd - Xd.mean(0)) / sd


def signed_mean_auc(Xo_cols, yo, d):
    return float(roc_auc_score(yo, (zscore(Xo_cols) * d).mean(1)))


def main():
    panel, ref = build_panel()
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    gi = {g: i for i, g in enumerate(genes)}
    data = {}
    for cl in panel:
        z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{CDIR}/{cl}_X.npz")
        if X.shape[0] < 100:
            log(f"skip {panel[cl][0]}: {X.shape[0]} cells cached"); continue
        Xb, yb = balance_platewise(normalize(X), z["y"], z["plates"])
        data[cl] = (Xb.tocsc(), yb)
        log(f"{panel[cl][0]} ({panel[cl][1]}): balanced {len(yb)} cells, {int(yb.sum())} drug")
    assert ref in data
    Xr, yr = data[ref]
    others = [cl for cl in data if cl != ref]
    det = np.asarray((Xr > 0).mean(axis=0)).ravel()
    detected = np.where(det >= DET)[0]
    mean_r = np.asarray(Xr.mean(axis=0)).ravel()
    q = np.quantile(mean_r[detected], np.linspace(0, 1, N_BINS + 1)); q[-1] += 1e-9
    bins = np.digitize(mean_r, q[1:-1])

    res = {"drug": "Adagrasib", "control": "DMSO_TF", "reference_line": panel[ref][0],
           "panel": {panel[cl][0]: {"cellosaurus": cl, "kras": panel[cl][1], "n_balanced": int(len(data[cl][1]))}
                     for cl in data},
           "protocol": "reference balanced plate-wise (seed 0), 60/40 stratified split per seed, top-60 by "
                       "folded train AUC, L2 logistic regression on standardised members; transfer AUC is "
                       "roc_auc_score(drug=1, decision_function) on the whole balanced target line, not folded",
           "topK": TOPK, "seeds": SEEDS, "n_null": N_NULL, "n_bins": N_BINS, "seeds_out": {}}
    members_out = {"reference_line": panel[ref][0], "genes_index": "symbol", "fits": {}}
    bands = {"full_60": (0, 60), "rank_1_20": (0, 20), "rank_21_40": (20, 40), "rank_41_60": (40, 60),
             "rank_61_120": (60, 120), "rank_121_300": (120, 300), "rank_301_600": (300, 600)}
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=s)
        Xtr, Xte, ytr, yte = Xr[itr], Xr[ite], yr[itr], yr[ite]
        aucs = mass_auc(Xtr, ytr)
        order = np.argsort(aucs)[::-1]
        top = order[:TOPK]
        Xtr_d = np.asarray(Xtr[:, top].todense()); Xte_d = np.asarray(Xte[:, top].todense())
        sc = StandardScaler().fit(Xtr_d)
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr_d), ytr)
        within = float(roc_auc_score(yte, clf.decision_function(sc.transform(Xte_d))))
        dirs = np.sign(Xtr_d[ytr == 1].mean(0) - Xtr_d[ytr == 0].mean(0)); dirs[dirs == 0] = 1
        f = float(min((dirs > 0).mean(), (dirs < 0).mean()))
        sm_within = signed_mean_auc(Xte_d, yte, dirs)
        bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(TOPK)]))
        single_within = single_auc(Xte_d[:, bi], yte)
        members_out["fits"][f"seed_{s}"] = {
            "members": [str(genes[c]) for c in top], "train_auc_folded": [round(float(aucs[c]), 4) for c in top],
            "coef": [round(float(w), 5) for w in clf.coef_[0]], "intercept": float(clf.intercept_[0]),
            "scaler_mean": [float(v) for v in sc.mean_], "scaler_scale": [float(v) for v in sc.scale_],
            "direction_train_mean_diff": [int(v) for v in dirs], "minority_fraction_f": f,
            "within_line_auc": round(within, 4), "within_line_signed_mean_auc": round(sm_within, 4),
            "best_single_gene": str(genes[top[bi]]), "best_single_auc": round(float(single_within), 4)}
        log(f"seed {s}: HOP62 within {within:.4f}, signed mean {sm_within:.4f}, f {f:.2f}, single {single_within:.3f}")

        rng = np.random.default_rng(100 + s)
        pool = np.setdiff1d(detected, top)
        need = np.bincount(bins[top], minlength=N_BINS)
        matched, rand = [], []
        for _ in range(N_NULL):
            mc = []
            for b, n_b in enumerate(need):
                if n_b:
                    cand = pool[bins[pool] == b]
                    mc.extend(rng.choice(cand, min(n_b, len(cand)), replace=False).tolist())
            matched.append(np.array(mc)); rand.append(rng.choice(pool, TOPK, replace=False))
        null_dirs = {}
        for kind, sets in (("matched", matched), ("random", rand)):
            for j, cols in enumerate(sets):
                a = np.asarray(Xtr[:, cols].todense())
                d = np.sign(a[ytr == 1].mean(0) - a[ytr == 0].mean(0)); d[d == 0] = 1
                null_dirs[(kind, j)] = d

        lines = {}
        for cl in others:
            Xo, yo = data[cl]
            Xo_d = np.asarray(Xo[:, top].todense())
            dec = clf.decision_function(sc.transform(Xo_d))
            a = float(roc_auc_score(yo, dec))
            row = {"kras": panel[cl][1], "transfer_auc_signed": round(a, 4), "transfer_auc_folded": round(max(a, 1 - a), 4),
                   "signed_mean_auc": round(signed_mean_auc(Xo_d, yo, dirs), 4)}
            for kind, sets in (("matched", matched), ("random", rand)):
                v = [signed_mean_auc(np.asarray(Xo[:, cols].todense()), yo, null_dirs[(kind, j)]) for j, cols in enumerate(sets)]
                row[f"null_{kind}_signed_mean"] = {"mean": round(float(np.mean(v)), 4), "max": round(float(max(v)), 4),
                                                   "min": round(float(min(v)), 4)}
            if s == 0:
                rb = np.random.default_rng(7)
                bs = []
                n = len(yo)
                for _ in range(N_BOOT):
                    ix = rb.integers(0, n, n)
                    if yo[ix].min() == yo[ix].max():
                        continue
                    bs.append(roc_auc_score(yo[ix], dec[ix]))
                row["bootstrap_95"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
            lines[panel[cl][0]] = row
            log(f"  -> {panel[cl][0]} ({panel[cl][1]}): signed {a:.4f} folded {max(a,1-a):.4f} "
                f"signed-mean {row['signed_mean_auc']:.4f} matched max {row['null_matched_signed_mean']['max']:.3f}")

        arms = {}
        arm_sets = {k: order[lo:hi] for k, (lo, hi) in bands.items()}
        arm_sets["random_60"] = rng.choice(detected, 60, replace=False)
        arm_sets["mapk_panel_curated"] = np.array([gi[g] for g in MAPK_PANEL if g in gi])
        for label, cols in arm_sets.items():
            a_tr = np.asarray(Xtr[:, cols].todense()); sca = StandardScaler().fit(a_tr)
            c2 = LogisticRegression(max_iter=3000, C=1.0).fit(sca.transform(a_tr), ytr)
            w = float(roc_auc_score(yte, c2.decision_function(sca.transform(np.asarray(Xte[:, cols].todense())))))
            per = {}
            for cl in others:
                Xo, yo = data[cl]
                per[panel[cl][0]] = round(float(roc_auc_score(yo, c2.decision_function(
                    sca.transform(np.asarray(Xo[:, cols].todense()))))), 4)
            g = [v for cl, v in zip(others, per.values()) if panel[cl][1] == "G12C"]
            ng = [v for cl, v in zip(others, per.values()) if panel[cl][1] != "G12C"]
            arms[label] = {"n_genes": int(len(cols)), "within": round(w, 4), "g12c_mean_signed": round(float(np.mean(g)), 4),
                           "non_g12c_mean_signed": round(float(np.mean(ng)), 4), "per_line_signed": per}
        res["seeds_out"][f"seed_{s}"] = {"reference_within_auc": round(within, 4), "lines": lines, "arms": arms}
        json.dump(res, open(f"{OUTD}/results/tahoe_adagrasib_signed.json", "w"), indent=2)
        json.dump(members_out, open(f"{OUTD}/results/tahoe_adagrasib_signed_members.json", "w"), indent=2)
        log(f"seed {s} done, interim written")

    # within-line chord AUC for every line (as the wide panel), for the regression of transfer on within-line AUC
    within_line = {}
    for cl in data:
        Xb, yb = data[cl]; ct = []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
            o = np.argsort(mass_auc(Xb[itr], yb[itr]))[::-1][:TOPK]
            a_tr = np.asarray(Xb[itr][:, o].todense()); sca = StandardScaler().fit(a_tr)
            c2 = LogisticRegression(max_iter=3000, C=1.0).fit(sca.transform(a_tr), yb[itr])
            ct.append(float(roc_auc_score(yb[ite], c2.decision_function(sca.transform(np.asarray(Xb[ite][:, o].todense()))))))
        within_line[panel[cl][0]] = {"kras": panel[cl][1], "mean": round(float(np.mean(ct)), 4), "sd": round(float(np.std(ct)), 4)}
        log(f"within-line {panel[cl][0]}: {np.mean(ct):.4f}")
    res["within_line_chord_auc"] = within_line

    # exact permutation of the G12C label over the scored lines, statistic = mean(G12C) - mean(non-G12C) of the
    # seed-averaged signed transfer AUC
    names = [panel[cl][0] for cl in others]
    lab = np.array([panel[cl][1] == "G12C" for cl in others])
    t_mean = np.array([np.mean([res["seeds_out"][f"seed_{s}"]["lines"][n]["transfer_auc_signed"] for s in SEEDS]) for n in names])
    obs = float(t_mean[lab].mean() - t_mean[~lab].mean())
    k = int(lab.sum()); n = len(lab)
    stats = [t_mean[list(c)].mean() - np.delete(t_mean, list(c)).mean() for c in itertools.combinations(range(n), k)]
    p = float(np.mean([st >= obs - 1e-12 for st in stats]))
    xs = np.array([within_line[nm]["mean"] for nm in names])
    slope, icpt = np.polyfit(xs, t_mean, 1)
    r = float(np.corrcoef(xs, t_mean)[0, 1])
    res["allele_test"] = {"scored_lines": names, "g12c": [bool(v) for v in lab], "transfer_mean_over_seeds": [round(float(v), 4) for v in t_mean],
                          "gap_g12c_minus_non": round(obs, 4), "n_permutations": len(stats), "p_one_sided": round(p, 4),
                          "transfer_on_within_line_auc": {"slope": round(float(slope), 4), "intercept": round(float(icpt), 4), "pearson_r": round(r, 4)}}
    log(f"ALLELE TEST: gap {obs:+.4f}, exact p {p:.4f} over {len(stats)} splits; transfer vs within-line r {r:.3f}")
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUTD}/results/tahoe_adagrasib_signed.json", "w"), indent=2)
    log("ADAGRASIB SIGNED COMPLETE")


if __name__ == "__main__":
    main()
