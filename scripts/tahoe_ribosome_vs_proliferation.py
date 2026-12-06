"""Is the ribosomal signal in the drug data a proliferation readout?

Ribosomal-protein genes move more under bortezomib than the snoRNA hosts do,
0.732 up against a matched null of 0.321, and they rise in every plate-matched
contrast tested here. Ribosome biogenesis tracks growth rate, so the obvious reading
is proliferation: cancer cells make ribosomes because they are dividing, and a
drug that stops them dividing should take the ribosomes with it.

That reading makes a prediction sharp enough to fail. If ribosomal-protein
expression is a proliferation readout, it must move WITH the cell cycle. A
cytotoxic proteasome inhibitor arrests and kills, so cell-cycle genes should
fall, and ribosomal proteins should fall with them. If instead cell-cycle genes
fall while ribosomal proteins rise, the two are dissociated and proliferation
is not the explanation, whatever else is.

REBUILT PLATE-MATCHED. The first version of this compared one plate-matched
contrast against three built as a flat draw, and that mixture is now known to
invent effects: rebuilding tofacitinib plate-matched moved an unrelated class
from 0.577 to 0.731 on the same genes. Every arm here is one construction, and
every class is the same gene list in every arm.

The cell-cycle lists are the Tirosh/Regev S and G2/M markers, taken verbatim
from bench/review_controls.py, which is where paper 1 got them. Using the same
lists is the point: paper 1 ruled proliferation out for the T cell ribosomal
signature with these genes (G2/M score AUC 0.54, and the ribosomal separation
unchanged at 0.998 after partialling the phase scores out), so a reader can set
the two answers side by side without wondering whether the definitions match.

Every class is tested against non-members matched on abundance AND biotype,
which for these classes means other protein-coding genes of the same
expression level. Mitoribosomal proteins are kept separate from cytoplasmic
ones on purpose: they are a different machine in a different compartment, and
if both move the story is not about the cytoplasmic ribosome.
"""
import base64
import json
import os
import re

import numpy as np

from bioask import interpret, loci

V = os.path.expanduser("~/Dev/GeneChords/viewer")
OUT = os.path.expanduser("~/Dev/GeneChords/results/tahoe/tahoe_ribosome_vs_proliferation_platematched.json")
SUMM = os.path.expanduser("~/Dev/GeneChords/cache/ixazomib")
CONTRASTS = [("bortezomib", "payload", "proteasome inhibitor, cytotoxic"),
             ("ixazomib", "summary", "proteasome inhibitor"),
             ("ixazomib citrate", "summary", "proteasome inhibitor"),
             ("dexamethasone", "summary", "glucocorticoid"),
             ("tofacitinib", "summary", "JAK inhibitor")]

# Verbatim from bench/review_controls.py, so paper 1 and paper 2 use one list.
S_GENES = ("MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 MLF1IP HELLS RFC2 "
           "RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 "
           "TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8").split()
G2M_GENES = ("HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 "
             "FAM64A SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 "
             "HN1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 "
             "ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA").split()

# Nucleolar rRNA processing and assembly. Curated here rather than taken from a
# database because the point is a small, unambiguous core: if making ribosomes
# is what changed, these change. Named individually so the list is auditable.
NUCLEOLAR = ("FBL NCL NPM1 NOP56 NOP58 DKC1 RRS1 BOP1 PES1 WDR12 DDX21 GNL3 "
             "RRP9 RRP1 RRP12 UTP4 UTP6 UTP14A UTP15 UTP18 UTP20 NOP2 NIP7 "
             "MYBBP1A POLR1A POLR1B RPF2 BYSL NOB1 TSR1 LTV1 PNO1").split()
TRANSLATION = re.compile(r"^(EIF[1-6]|EEF[12])")


def load(tag, kind):
    if kind == "payload":
        P = json.load(open(f"{V}/bortezomib_payload.json"))
        return (list(P["names"]),
                np.frombuffer(base64.b64decode(P["delta_exact"]), dtype=np.float32),
                np.frombuffer(base64.b64decode(P["mean_a"]), dtype=np.uint8).astype(float))
    z = np.load(f"{SUMM}/{tag.replace(' ', '_')}_sw480_summary.npz", allow_pickle=True)
    return list(z["genes"].astype(str)), z["delta"], z["mean_a"]


names0, _, _ = load(*CONTRASTS[0][:2])
_det = None
for _t, _k, _ in CONTRASTS:
    _n, _, _m = load(_t, _k)
    assert _n == names0
    _det = (_m > 0) if _det is None else (_det & (_m > 0))
COMMON = set(np.array(names0)[_det])
print(f"{len(COMMON):,} features detected in all {len(CONTRASTS)} contrasts")
bt = {n: (loci.locus(n) or {}).get("biotype", "") for n in names0}
pc = lambda n: bt[n] == "protein_coding"

CLASSES = {
    "cytoplasmic ribosomal proteins":
        lambda n: pc(n) and bool(re.match(r"^(RPL|RPS|RPLP|FAU)", n)),
    "mitoribosomal proteins":
        lambda n: pc(n) and bool(re.match(r"^(MRPL|MRPS)", n)),
    "translation factors (EIF, EEF)":
        lambda n: pc(n) and bool(TRANSLATION.match(n)),
    "nucleolar rRNA processing":
        lambda n: pc(n) and n in set(NUCLEOLAR),
    "cell cycle, S phase (Tirosh)":
        lambda n: pc(n) and n in set(S_GENES),
    "cell cycle, G2/M (Tirosh)":
        lambda n: pc(n) and n in set(G2M_GENES),
}

res = {"cell_cycle_lists": "Tirosh/Regev, verbatim from bench/review_controls.py",
       "nucleolar_list": NUCLEOLAR, "contrasts": {}}

for tag, kind, moa in CONTRASTS:
    names, dx, ma = load(tag, kind)
    assert names == names0
    bgd = {"genes": names, "delta": dx.tolist(), "mean": ma.tolist()}
    idx = {n: i for i, n in enumerate(names)}
    print(f"\n{'=' * 74}\n{tag}  ({moa})\n{'=' * 74}")
    print(f"{'class':<34} {'n':>4} {'up':>6} {'null':>6} {'excess':>7} "
          f"{'mean d':>8}")
    res["contrasts"][tag] = {"moa": moa, "classes": {}}
    for label, ok in CLASSES.items():
        members = [n for n in names if n in COMMON and ok(n)]
        if len(members) < 10:
            print(f"{label:<34} only {len(members)} detected, skipped")
            continue
        r = interpret.class_test(members, bgd)
        if not r:
            continue
        r["excess"] = round(r["frac_up"] - r["frac_up_null"], 3)
        res["contrasts"][tag]["classes"][label] = r
        print(f"{label:<34} {r['n']:>4} {r['frac_up']:>6.3f} "
              f"{r['frac_up_null']:>6.3f} {r['excess']:>+7.3f} "
              f"{r['mean_delta']:>+8.4f}")

    rib = res["contrasts"][tag]["classes"].get("cytoplasmic ribosomal proteins")
    g2m = res["contrasts"][tag]["classes"].get("cell cycle, G2/M (Tirosh)")
    if rib and g2m:
        verdict = ("DISSOCIATED: ribosomal up, cell cycle down"
                   if rib["excess"] > 0.1 > -0.05 > g2m["excess"] else
                   "same direction" if rib["excess"] * g2m["excess"] > 0 else
                   "mixed")
        res["contrasts"][tag]["ribosome_vs_cellcycle"] = verdict
        print(f"  -> {verdict}")

json.dump(res, open(OUT, "w"), indent=2)
print(f"\nwrote {OUT}")
