"""Patient-tissue test of the dexamethasone response chord (GSE73578).

Childhood ALL patients on systemic glucocorticoid monotherapy, profiled
before treatment and 6/8/24 hours in (Affymetrix HG-U133 Plus 2.0). The
chord is fitted on Tahoe SW480 cells, mitochondrial transcripts barred, and
applied to patient arrays with FIXED weights.

Committed before looking at any patient data:
  DIRECTION   the chord score must RISE from 0h to on-treatment. A fall is
              a failure, not a finding.
  POSITIVE    FKBP5 and TSC22D3 (GILZ) must also rise; if they do not, the
              cohort lacks power and our result is uninformative.
  NEGATIVE    a size-matched random-gene chord and the bortezomib
              proteostasis chord should not track treatment.
  PAIRED      every comparison is within patient (later timepoint minus
              that patient's own 0h), so patient variation cancels.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_gse73578.py
Out: results/tahoe_gse73578_validation.json
"""
from __future__ import annotations
import gzip, json, os, time, urllib.request
import numpy as np
from scipy import sparse, stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
GEO = "/media/tansel/PHEAVEN2/GEO"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
IMM = f"{OUTD}/cache/CVCL_0546_immune"
ADIR = f"{OUTD}/cache/adagrasib"
MATRIX = f"{GEO}/GSE73578_series_matrix.txt.gz"
ANNOT = f"{GEO}/GPL570.annot.gz"
TOPK = 60
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def fit_chord(Xb, yb, genes, allowed, seed=0, k=TOPK, randomise=False):
    """Fit on Tahoe; return {gene: coefficient} with the sign convention
    'higher score = more drug-like'."""
    itr, _ = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=seed)
    Xtr, ytr = Xb[itr], yb[itr]
    if randomise:
        det = np.asarray((Xb > 0).mean(axis=0)).ravel()
        pool = np.where((det >= 0.01) & allowed)[0]
        cols = np.random.default_rng(seed).choice(pool, k, replace=False)
    else:
        ok = np.where(allowed)[0]
        cols = ok[np.argsort(mass_auc(Xtr, ytr)[ok])[::-1][:k]]
    a = np.asarray(Xtr[:, cols].todense())
    sc = StandardScaler().fit(a)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(a), ytr)
    return {str(genes[c]): float(w) for c, w in zip(cols, clf.coef_[0])}


def load_geo():
    if not os.path.exists(ANNOT):
        log("fetching GPL570 annotation")
        urllib.request.urlretrieve(
            "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz", ANNOT)
    probe2sym = {}
    with gzip.open(ANNOT, "rt", encoding="latin-1") as fh:
        # GEO .annot files open with ^Annotation / !Annotation_* metadata; the
        # real table starts after the platform_table_begin marker and its first
        # line is the header. Anchor on the marker rather than guessing.
        in_table, header, gi = False, None, None
        for line in fh:
            s = line.rstrip("\n")
            if not in_table:
                if s.startswith("!platform_table_begin") or s.startswith("!Platform_table_begin"):
                    in_table = True
                continue
            if s.startswith("!platform_table_end") or s.startswith("!Platform_table_end"):
                break
            parts = s.split("\t")
            if header is None:
                header = parts
                gi = next((i for i, h in enumerate(parts)
                           if "symbol" in h.strip('"').lower()), None)
                if gi is None:
                    raise SystemExit(f"no gene-symbol column in table header: {parts[:8]}")
                log(f"annotation gene-symbol column: {parts[gi]!r} (index {gi})")
                continue
            if len(parts) > gi and parts[gi].strip():
                probe2sym[parts[0].strip()] = parts[gi].split("///")[0].strip()
    log(f"GPL570 annotation: {len(probe2sym)} probes mapped")

    titles, samples, rows, probes = None, None, [], []
    with gzip.open(MATRIX, "rt", encoding="latin-1") as fh:
        in_table = False
        for line in fh:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True; continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                parts = line.rstrip("\n").split("\t")
                if parts[0] == '"ID_REF"':
                    samples = [x.strip('"') for x in parts[1:]]
                    continue
                probes.append(parts[0].strip('"'))
                rows.append([np.nan if v in ("", "null", "NA") else float(v) for v in parts[1:]])
    M = np.array(rows, dtype=np.float32)
    log(f"expression matrix: {M.shape[0]} probes x {M.shape[1]} samples "
        f"(range {np.nanmin(M):.2f} to {np.nanmax(M):.2f})")
    return titles, samples, probes, M, probe2sym


CHORDS = f"{OUTD}/cache/gse73578_chords.json"


def main():
    genes = np.load(f"{ADIR}/genes.npy", allow_pickle=True).astype(str)
    if os.path.exists(CHORDS):
        c = json.load(open(CHORDS))
        dex_chord, rnd_chord, bor_chord = c["dex"], c["rnd"], c["bor"]
        log("loaded cached chords")
        return finish(dex_chord, rnd_chord, bor_chord)
    allowed = ~np.char.startswith(genes, "MT-")

    # --- dexamethasone chord (and bortezomib chord as an unrelated control) ---
    z2 = np.load(f"{V2}_meta.npz", allow_pickle=True)
    Xall = sparse.load_npz(f"{V2}_X.npz")
    ctrl = z2["y"] == 0
    Xc, cpl = Xall[ctrl], z2["plates"][ctrl]
    zm = np.load(f"{IMM}_meta.npz", allow_pickle=True)
    Xd = sparse.load_npz(f"{IMM}_X.npz"); drug_of, dpl = zm["drug"], zm["plates"]
    rng = np.random.default_rng(0)
    m = drug_of == "Dexamethasone"
    Xp, pp = Xd[np.where(m)[0]], dpl[m]
    keep = []
    for p in np.unique(pp):
        cand = np.where(cpl == p)[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((pp == p).sum()), len(cand)), replace=False))
    Xb = normalize(sparse.vstack([Xp, Xc[np.concatenate(keep)]]).tocsr())
    yb = np.concatenate([np.ones(Xp.shape[0], np.int8), np.zeros(Xb.shape[0] - Xp.shape[0], np.int8)])
    dex_chord = fit_chord(Xb, yb, genes, allowed)
    rnd_chord = fit_chord(Xb, yb, genes, allowed, randomise=True)
    log(f"dexamethasone chord fitted: {len(dex_chord)} genes")

    Xb2, yb2 = normalize(Xall), z2["y"]
    bor_chord = fit_chord(Xb2, yb2, genes, allowed)
    log(f"bortezomib control chord fitted: {len(bor_chord)} genes")
    json.dump({"dex": dex_chord, "rnd": rnd_chord, "bor": bor_chord}, open(CHORDS, "w"))
    return finish(dex_chord, rnd_chord, bor_chord)


def finish(dex_chord, rnd_chord, bor_chord):

    # --- patient arrays ---
    titles, samples, probes, M, probe2sym = load_geo()
    patient, hour = [], []
    for t in titles:
        pid, _, hh = t.partition(",")
        patient.append(pid.strip())
        try:
            hour.append(float(hh.strip().lower().replace("h", "")))
        except ValueError:
            hour.append(np.nan)
    patient, hour = np.array(patient), np.array(hour)
    log(f"{len(set(patient))} patients; timepoints {sorted(set(hour[~np.isnan(hour)]))}")

    # probe -> gene, keeping the probe with the highest mean signal per gene
    order = np.argsort(-np.nanmean(M, axis=1))
    gene_row, seen = {}, set()
    for i in order:
        s = probe2sym.get(probes[i])
        if s and s not in seen:
            seen.add(s); gene_row[s] = i
    Z = np.zeros_like(M)
    mu, sd = np.nanmean(M, axis=1, keepdims=True), np.nanstd(M, axis=1, keepdims=True) + 1e-9
    Z = (M - mu) / sd
    log(f"{len(gene_row)} genes mapped from probes")

    def score(chord):
        s = np.zeros(M.shape[1]); found = 0
        for g, w in chord.items():
            i = gene_row.get(g) or gene_row.get(g.upper())
            if i is not None:
                s += w * np.nan_to_num(Z[i]); found += 1
        if found < 0.3 * len(chord):
            raise SystemExit(f"ABORT: only {found}/{len(chord)} chord genes found on the array. "
                             "That is a mapping failure, not a negative result.")
        return s, found

    def paired(sc):
        deltas, per_patient = [], {}
        for p in sorted(set(patient)):
            idx = np.where(patient == p)[0]
            base = [i for i in idx if hour[i] == 0]
            post = [i for i in idx if hour[i] > 0]
            if not base or not post:
                continue
            d = float(np.mean(sc[post]) - np.mean(sc[base]))
            deltas.append(d); per_patient[p] = round(d, 3)
        deltas = np.array(deltas)
        w = stats.wilcoxon(deltas) if len(deltas) > 5 else None
        return {"n_patients": int(len(deltas)),
                "mean_delta": round(float(deltas.mean()), 4),
                "median_delta": round(float(np.median(deltas)), 4),
                "frac_rising": round(float((deltas > 0).mean()), 3),
                "wilcoxon_p": (round(float(w.pvalue), 6) if w is not None else None),
                "per_patient": per_patient}

    res = {"cohort": "GSE73578 (childhood ALL, systemic glucocorticoid monotherapy)",
           "platform": "GPL570", "prediction": "dexamethasone chord score RISES on treatment",
           "n_samples": int(M.shape[1]), "results": {}}
    for label, chord in [("dexamethasone_chord", dex_chord),
                         ("random_chord_control", rnd_chord),
                         ("bortezomib_chord_control", bor_chord)]:
        s, found = score(chord)
        r = paired(s)
        r["genes_found_on_array"] = f"{found}/{len(chord)}"
        res["results"][label] = r
        log(f"{label:26} {found}/{len(chord)} genes | mean delta {r['mean_delta']:+.3f} | "
            f"{r['frac_rising']:.0%} of {r['n_patients']} patients rising | p={r['wilcoxon_p']}")
    for g in ["FKBP5", "TSC22D3", "PER1", "DDIT4", "ARGLU1"]:
        i = gene_row.get(g)
        if i is None:
            continue
        r = paired(np.nan_to_num(Z[i]))
        res["results"][f"marker_{g}"] = r
        log(f"marker {g:10} mean delta {r['mean_delta']:+.3f} | "
            f"{r['frac_rising']:.0%} rising | p={r['wilcoxon_p']}")
    json.dump(res, open(f"{OUTD}/results/tahoe_gse73578_validation.json", "w"), indent=2)
    log("GSE73578 VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
