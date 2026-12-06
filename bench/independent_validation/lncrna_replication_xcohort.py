"""Cross-cohort replication of the antisense-lncRNA programme across three full-length T-cell cancer
datasets (Zhang lab): GSE99254 NSCLC, GSE98638 HCC, GSE108989 CRC. Cohort-agnostic tests (no reliance
on identical cluster labels): (a) are the lncRNAs that discriminate T-cell state enriched for natural
antisense transcripts, and (b) do the key antisense lncRNAs co-vary with their sense partner. If both
reproduce in all three cancers, the antisense module is a real, reproducible finding."""
from __future__ import annotations
import json, os, re, urllib.request
import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..", "..", "results", "attribution_de")
COHORTS = {
    "GSE99254_NSCLC": ("GSE99nnn/GSE99254", "GSE99254_NSCLC.TCell.S12346.TPM.txt.gz"),
    "GSE98638_HCC":   ("GSE98nnn/GSE98638", "GSE98638_HCC.TCell.S5063.TPM.txt.gz"),
    "GSE108989_CRC":  ("GSE108nnn/GSE108989", "GSE108989_CRC.TCell.S11138.TPM.txt.gz"),
}
LNC = re.compile(r"^(LINC\d|LOC\d|SNHG\d|MIR\d+HG|.*-AS\d+|A[CLP]\d{6})$|^("
                 r"MALAT1|NEAT1|XIST|MEG3|GAS5|NORAD|FTX|TUG1|H19|PVT1|ZFAS1|CRNDE)$", re.I)
AS = re.compile(r"^(.+?)-AS\d+$")
# key state-specific antisense pairs from GSE99254 (the credible, moderate ones)
KEY = ["ENTPD1-AS1", "ZEB2-AS1", "LEF1-AS1", "IL21R-AS1", "ADORA2A-AS1", "CD27-AS1"]


def load(cohort):
    sub, fn = COHORTS[cohort]; dst = os.path.join(DATA, fn)
    if not os.path.exists(dst):
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{sub}/suppl/{fn}"
        print(f"downloading {cohort} ...", flush=True); urllib.request.urlretrieve(url, dst)
    df = pd.read_csv(dst, sep="\t")
    sym = df.iloc[:, 1].astype(str).to_numpy() if df.columns[1] in ("symbol", "geneSymbol") else \
          df.iloc[:, 0].astype(str).to_numpy()
    ncol = 2 if df.shape[1] > 1 and not str(df.columns[1]).startswith(("P", "N", "T")) else 1
    cells = df.columns[ncol:]
    M = df.iloc[:, ncol:].to_numpy(np.float32).T
    typ = np.array([str(c)[2:3] for c in cells])           # 3rd char = major T-cell group
    lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
    return np.log1p(M / lib * 1e6), sym, typ


def analyse(cohort):
    X, sym, typ = load(cohort)
    symU = np.char.upper(sym.astype(str)); idx = {g: i for i, g in enumerate(symU)}
    # keep types with >=50 cells
    vc = pd.Series(typ).value_counts(); types = vc[vc >= 50].index.tolist()
    keep = np.isin(typ, types)
    X = X[keep]; typ = typ[keep]
    is_lnc = np.array([bool(LNC.match(g)) for g in sym]); det = (X > 0).mean(0)
    use = is_lnc & (det >= 0.05)
    groups = {t: np.where(typ == t)[0] for t in types}
    # discrimination: Kruskal-Wallis across types, per lncRNA
    eff = []
    for j in np.where(use)[0]:
        try:
            h, p = kruskal(*[X[groups[t], j] for t in types]); eff.append((j, h))
        except ValueError:
            eff.append((j, 0.0))
    eff.sort(key=lambda x: x[1], reverse=True)
    top = [sym[j] for j, _ in eff[:40]]
    n_as = sum(bool(AS.match(g)) for g in top)
    # key-pair concordance
    pairs = []
    for k in KEY:
        s = AS.match(k).group(1).upper()
        if k.upper() in idx and s in idx:
            rho, _ = spearmanr(X[:, idx[k.upper()]], X[:, idx[s]])
            pairs.append((k, round(float(rho), 3)))
        else:
            pairs.append((k, None))
    print(f"\n[{cohort}] cells={keep.sum()} types={types} lncRNAs={use.sum()}", flush=True)
    print(f"  antisense in top-40 discriminators: {n_as}/40", flush=True)
    print(f"  key sense-antisense rho: {pairs}", flush=True)
    return n_as, pairs


def main():
    res = {c: analyse(c) for c in COHORTS}
    print("\n=== CROSS-COHORT SUMMARY ===")
    print(f"{'cohort':18s} antisense/40   ENTPD1-AS1  ZEB2-AS1  LEF1-AS1  IL21R-AS1  ADORA2A-AS1  CD27-AS1")
    for c, (n_as, pairs) in res.items():
        d = dict(pairs)
        print(f"{c:18s} {n_as:>8d}     " + "  ".join(f"{str(d.get(k)):>9s}" for k in KEY))
    # Persist it. This printed to stdout only, so Supplementary Table S3 cited
    # a single-cohort CSV for a three-cohort claim and nothing on disk backed
    # the replication.
    out = {"design": "cohort-agnostic replication across three full-length T-cell "
                     "cancer datasets: antisense share of the top-40 state "
                     "discriminators, and sense-antisense concordance for the key "
                     "pairs. Spearman rho, pooled across T-cell types within a cohort.",
           "key_pairs": KEY,
           "cohorts": {c: {"antisense_in_top40": int(n_as), "of": 40,
                           "sense_antisense_rho": dict(pairs)}
                       for c, (n_as, pairs) in res.items()}}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "lncrna_xcohort_replication.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    pd.DataFrame([{"cohort": c, "antisense_in_top40": n_as,
                   **{k: dict(pairs).get(k) for k in KEY}}
                  for c, (n_as, pairs) in res.items()]).to_csv(
        os.path.join(OUT, "lncrna_xcohort_replication.csv"), index=False)
    print("\nwrote lncrna_xcohort_replication.json and .csv to", OUT)


if __name__ == "__main__":
    main()
