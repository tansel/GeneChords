"""Figure: the well-position signature and the readers that remove it (four panels).

(a) Plate layout recovered from sample ids: vehicle, adagrasib and trametinib positions per plate.
(b) A vehicle chord fitted on one plate's two vehicle wells, scored on every other plate (folded
    AUC, 182 pairs) against its own plate's held-out cells.
(c) Adagrasib chords fitted at position 93, scored on plate 14 (same position) and plate 13
    (positions 20 to 23), per line, G12C against other KRAS alleles.
(d) Dabrafenib contrasts read by the HOP62 trametinib chord and by the MPAS list, per line,
    BRAF V600E against wild type.
Writes paper/figures/staging/CFig6_position_signature.{png,svg}. Move into paper/figures and
renumber the later CFig files before building with the slot in the text.
"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="results/tahoe/"; OUT="paper/figures/staging/CFig6_position_signature"
lopo=json.load(open(R+"tahoe_lopo.json")); pos=json.load(open(R+"tahoe_position_control.json")); rd=json.load(open(R+"tahoe_braf_mapk_reader.json"))
fig, ax = plt.subplots(2, 2, figsize=(11, 8.2)); ax=ax.ravel()
G12C="#b23a48"; OTH="#4a6fa5"; GREY="#777777"
# (a) layout
a=ax[0]
veh={p:(94,95) for p in range(1,15)}; veh[13]=(22,23)
ada={p:[93] for p in range(1,15)}; ada[7]=[81,93]; ada[8]=[81,93]; ada[9]=[81,93]; ada[13]=[20,21]
tram={1:[34],2:[34],3:[34],10:[68],11:[68],12:[68]}
for p in range(1,15):
    a.scatter(veh[p], [p,p], marker="s", s=28, color=GREY, label="vehicle" if p==1 else None)
    a.scatter(ada[p], [p]*len(ada[p]), marker="o", s=30, color=G12C, label="adagrasib" if p==1 else None)
    if p in tram: a.scatter(tram[p], [p], marker="^", s=34, color=OTH, label="trametinib" if p==1 else None)
a.set_xlim(-2, 97); a.set_ylim(14.8, 0.2); a.set_xlabel("well position within plate (sample id minus the plate's first)"); a.set_ylabel("plate")
a.set_yticks(range(1,15)); a.legend(frameon=False, loc="lower left", fontsize=8); a.set_title("a  Control and drug positions on the fourteen plates", loc="left", fontsize=10)
# (b) vehicle chord across plates
b=ax[1]
B=lopo["B_vehicle_chord_across_plates"]; fold=[r["auc_folded"] for r in B["rows"]]
import re
within=[float(m) for m in re.findall(r"B fit plate\d+: within-plate held-out ([0-9.]+)", open("logs/cc2_lopo.log").read())]  # per fit plate; the lopo record keeps only the median
assert len(within)==14, len(within)
rng=np.random.default_rng(0)
b.scatter(rng.normal(0,0.05,len(fold)), fold, s=9, color=GREY, alpha=0.6)
b.scatter(rng.normal(1,0.05,len(within)), within, s=22, color="black")
b.hlines([np.median(fold), np.median(within)], [-0.25,0.75], [0.25,1.25], color="black", lw=1.5)
b.axhline(0.5, color="black", lw=0.6, ls=":")
b.set_xticks([0,1]); b.set_xticklabels([f"scored on another plate\n(folded, {len(fold)} plate pairs)", "scored on its own plate\n(held-out cells, 14 plates)"])
b.set_ylabel("AUC, vehicle well 94 against vehicle well 95"); b.set_ylim(0.4, 1.0)
b.set_title("b  A vehicle chord crosses plates", loc="left", fontsize=10)
# (c) adagrasib at a new position
c=ax[2]
order=["HOP62","MIA PaCa-2","NCI-H2030","NCI-H1792","NCI-H23","SW480","NCI-H460","PANC-1","LoVo","Hs 766T","A549"]
A=pos["A_adagrasib"]
for k,n in enumerate(order):
    col=G12C if A[n]["kras"]=="G12C" else OTH
    c.plot([A[n]["fit93_heldout_plate14_same_position"], A[n]["fit93_score_plate13"]], [k,k], color=col, lw=1, alpha=0.6)
    c.scatter(A[n]["fit93_heldout_plate14_same_position"], k, marker="o", color=col, s=30)
    c.scatter(A[n]["fit93_score_plate13"], k, marker="D", color=col, s=30)
c.axvline(0.5, color="black", lw=0.6, ls=":"); c.set_yticks(range(len(order))); c.set_yticklabels([f"{n} ({A[n]['kras']})" for n in order], fontsize=8); c.invert_yaxis()
c.set_xlabel("AUC of the chord fitted at position 93")
c.scatter([],[],marker="o",color="black",label="plate 14, same position"); c.scatter([],[],marker="D",color="black",label="plate 13, positions 20 to 23"); c.legend(frameon=False, fontsize=8, loc="lower right")
c.set_xlim(0.25, 1.0); c.set_title("c  Adagrasib chords at the regular position and at plate 13's", loc="left", fontsize=10)
# (d) dabrafenib readers
d=ax[3]
lines=["HT-29","C32","SW1417","RKO","LOX-IMVI","RPMI-7951","COLO 205","NCI-H460","SW480","LoVo","HOP62","PANC-1","NCI-H2030"]
D=rd["braf"]["Dabrafenib"]
for k,n in enumerate(lines):
    col=G12C if D[n]["braf"]=="V600E" else OTH
    d.scatter(D[n]["trametinib_chord_auc"], k, marker="o", color=col, s=30)
    d.scatter(D[n]["mpas_signed_auc"], k, marker="s", color=col, s=26, facecolors="none")
d.axvline(0.5, color="black", lw=0.6, ls=":"); d.set_yticks(range(len(lines))); d.set_yticklabels([f"{n} ({'V600E' if D[n]['braf']=='V600E' else 'BRAF wt'})" for n in lines], fontsize=8); d.invert_yaxis()
d.set_xlabel("signed AUC on the dabrafenib contrast"); d.set_xlim(0.4, 0.95)
d.scatter([],[],marker="o",color="black",label="trametinib chord from HOP62"); d.scatter([],[],marker="s",facecolors="none",edgecolors="black",label="MPAS list, no fitting"); d.legend(frameon=False, fontsize=8, loc="lower right")
d.set_title("d  Readers fitted elsewhere resolve BRAF V600E", loc="left", fontsize=10)
for x in ax: x.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT+".png", dpi=200); fig.savefig(OUT+".svg"); print("wrote", OUT)
