"""Cross-species control panel: does a ribosomal-protein signature separate
MOUSE naive from effector-memory (TEM) CD4 the way it does in human, and does
it survive the same controls (sequencing depth, cell cycle, effectorness)?

Data: Elyahu 2019, Broad Single Cell Portal SCP490 (processed matrix + metadata),
mouse C57BL/6 spleen CD4, 10x 3'. Read-only, matrix-level (no DeepMapper CNN).
Memory-safe: streams only ribosomal + cell-cycle + marker genes, never the full
matrix. Mirrors the human memory-vs-rest ribosomal headline (paper Section 2.2).

Run:  /opt/anaconda3/envs/deepmapper/bin/python bench/mouse_crossspecies_ribo.py
"""
import re, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

D = "data/SCP490/"

# ---- gene panels (mouse symbol casing) ----
def is_ribo(g):
    if g.startswith("Rps6k"): return False           # exclude S6 kinases
    return bool(re.match(r"^Rp[ls]\d", g)) or g in {"Rplp0","Rplp1","Rplp2","Rpsa","Fau"}

S_GENES = set("""Mcm5 Pcna Tyms Fen1 Mcm2 Mcm4 Rrm1 Ung Gins2 Mcm6 Cdca7 Dtl Prim1
Uhrf1 Cenpu Hells Rfc2 Rpa2 Nasp Rad51ap1 Gmnn Wdr76 Slbp Ccne2 Ubr7 Pold3 Msh2
Atad2 Rad51 Rrm2 Cdc45 Cdc6 Exo1 Tipin Dscc1 Blm Casp8ap2 Usp1 Clspn Pola1 Chaf1b
Brip1 E2f8""".split())
G2M_GENES = set("""Hmgb2 Cdk1 Nusap1 Ube2c Birc5 Tpx2 Top2a Ndc80 Cks2 Nuf2 Cks1b
Mki67 Tmpo Cenpf Tacc3 Pimreg Smc4 Ccnb2 Ckap2l Ckap2 Aurkb Bub1 Kif11 Anp32e
Tubb4b Gtse1 Kif20b Hjurp Cdca3 Jpt1 Cdc20 Ttk Cdc25c Kif2c Rangap1 Ncapd2 Dlgap5
Cdca2 Cdca8 Ect2 Kif23 Hmmr Aurka Psrc1 Anln Lbr Ckap5 Cenpe Ctcf Nek2 G2e3 Gas2l3
Cbx5 Cenpa""".split())
NAIVE_MK = set("Sell Ccr7 Lef1 Tcf7 Il7r Bach2 Satb1 Foxp1".split())
EFF_MK   = set("S100a4 S100a6 Cd44 Ccl5 Gzmk Gzmb Id2 Klrg1 Anxa1 Lgals1 Lgals3 Crip1 Vim Cd40lg Itgb1".split())
CAPTURE  = S_GENES | G2M_GENES | NAIVE_MK | EFF_MK

# ---- metadata: barcode -> (label, age, nUMI) ----
meta = {}
with open(D+"Metadata.txt", encoding="latin-1") as fh:
    fh.readline(); fh.readline()
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        bc, nUMI, age, sub = f[0], float(f[2]), f[6], f[7]
        if sub == "TEM": lab = 1
        elif sub.startswith("Na") and "Isg" not in sub: lab = 0   # main Naive
        else: continue
        meta[bc] = (lab, age, nUMI)

# ---- matrix header -> kept columns ----
fh = open(D+"RawData1.csv")
header = fh.readline().rstrip("\n").split(",")
keep, labels, ages, numis = [], [], [], []
for i, bc in enumerate(header):
    if i and bc in meta:
        lab, age, nu = meta[bc]; keep.append(i); labels.append(lab); ages.append(age); numis.append(nu)
keep = np.array(keep); y = np.array(labels); ages = np.array(ages); numis = np.array(numis, float)

# ---- stream rows: capture ribosomal + control-panel genes only ----
ribo, capt = {}, {}
for ln in fh:
    g, rest = ln.split(",", 1)
    tgt = ribo if is_ribo(g) else (capt if g in CAPTURE else None)
    if tgt is None: continue
    vals = rest.rstrip("\n").split(",")
    tgt[g] = np.array([float(vals[i-1]) for i in keep])
fh.close()

# normalise (CPM by nUMI, log1p)
def norm(mat): return np.log1p(mat / numis[:, None] * 1e4)
Xr = norm(np.vstack(list(ribo.values())).T)                       # cells x ribo
def score(genes):
    cols = [capt[g] for g in genes if g in capt]
    return norm(np.vstack(cols).T).mean(1) if cols else np.zeros(len(y))
S, G2M = score(S_GENES), score(G2M_GENES)
eff = score(EFF_MK) - score(NAIVE_MK)                             # effectorness proxy
print(f"cells: naive={ (y==0).sum() } TEM={ (y==1).sum() } | ribo genes={Xr.shape[1]} "
      f"| S markers={sum(g in capt for g in S_GENES)} G2M={sum(g in capt for g in G2M_GENES)}")

def auc(X, yy):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    s = cross_val_score(LogisticRegression(max_iter=2000, class_weight="balanced"),
                        X, yy, cv=cv, scoring="roc_auc")
    return float(s.mean()), float(s.std())

def residualise(X, covs):
    C = np.column_stack([np.ones(len(y))] + covs)
    return X - C @ (np.linalg.pinv(C) @ X)

res = {}
def report(tag, X, yy, mask=None):
    if mask is not None: X, yy = X[mask], yy[mask]
    m, sd = auc(X, yy); res[tag] = round(m, 3)
    print(f"  {tag:48s} AUC {m:.3f} +/- {sd:.3f}")

ln_nu = np.log1p(numis)
print("\n=== Naive vs TEM, ALL ages ===")
report("ribosomal_only", Xr, y)
report("library_size_alone(baseline)", ln_nu[:, None], y)
report("ribo_resid_depth", residualise(Xr, [ln_nu]), y)
report("ribo_resid_cellcycle", residualise(Xr, [S, G2M]), y)
report("ribo_resid_effectorness", residualise(Xr, [eff]), y)
report("ribo_resid_depth+cycle+effectorness(joint)", residualise(Xr, [ln_nu, S, G2M, eff]), y)

mY = ages == "Young"
print(f"\n=== YOUNG only (resting; n={mY.sum()}, TEM={ (y[mY]==1).sum() }) ===")
report("young_ribosomal_only", Xr, y, mY)
report("young_ribo_resid_joint", residualise(Xr, [ln_nu, S, G2M, eff]), y, mY)

json.dump(res, open("results/mouse_crossspecies_ribo.json", "w"), indent=2)
print("\nwrote results/mouse_crossspecies_ribo.json")
