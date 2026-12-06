"""Figure for the micropeptides section: CD8 P-sites coloured by frame over three ORFs.

Descriptive only. P-sites from the 34-nt reads of all 12 CD8 Ribo-seq libraries (offset 13, the length and offset
every library passed at under amendment 4c), on the transcript coordinates RiboCode used (tx.final.bam), pooled.
Panels: the humanin ORF in MT-RNR2, the strongest RiboCode ORF in MALAT1, and the strongest in PRKCQ-AS1, one of the
five non-host CD8 genes. Frames are counted from each ORF's start codon.

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords with the riboseq env.
Out: results/sorf/fig_e8_psites.png, .pdf and fig_e8_psites.json (the counts behind the plot).
"""
import glob, json, re
import pysam
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "/media/tansel/SSDExtea/riboseq"
R = "/media/tansel/PHEAVEN2/GeneChords/results/sorf"
RC = f"{B}/ribocode/cd8_ribo_f50/ribocode_cd8_ribo_f50.txt"
LEN, OFF, FLANK = 34, 13, 45
COL = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}
INK, MUTED, SURF = "#1f1f1e", "#6b6a64", "#fcfcfb"
STD = {a + b + c: aa for (a, b, c), aa in zip(((x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"),
       "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}


def best_orf(gene):
    best = None
    for line in open(RC):
        p = line.rstrip("\n").split("\t")
        if len(p) > 5 and p[5] == gene:
            pv = float(p[27])
            if best is None or pv < best[0]:
                best = (pv, p[2].split(".")[0], int(p[10]), int(p[11]), p[28], int(p[18]), int(p[19]), int(p[20]))
    return best


def humanin():
    """MT-RNR2 transcript and the humanin ORF on it (standard code)."""
    for line in open(f"{B}/ref/genes.gtf"):
        if '\ttranscript\t' in line and 'gene_name "MT-RNR2"' in line:
            p = line.split("\t")
            tid = re.search(r'transcript_id "([^".]+)', p[8]).group(1)
            s, e = int(p[3]), int(p[4])
            break
    seq = pysam.FastaFile(f"{B}/ref/genome.fa").fetch("chrM", s - 1, e).upper()
    for f in range(3):
        aa = "".join(STD.get(seq[i:i + 3], "X") for i in range(f, len(seq) - 2, 3))
        k = aa.find("MAPRGFSCLLLLTSEIDLPVKRRA")
        if k >= 0:
            t0 = f + 3 * k + 1                      # 1-based start on the transcript
            return (None, tid, t0, t0 + 3 * 24 + 2, "MAPRGFSCLLLLTSEIDLPVKRRA")
    raise SystemExit("humanin not found")


def psites(tid, lo, hi):
    counts = {}
    bams = sorted(glob.glob(f"{B}/aligned/cd8_ribo/*/tx.final.bam"))
    for b in bams:
        with pysam.AlignmentFile(b) as fh:
            names = {n.split(".")[0]: n for n in fh.references}
            for r in fh.fetch(names[tid], max(0, lo - 60), hi + 60):
                if r.is_reverse or r.is_unmapped or r.query_length != LEN:
                    continue
                ps = r.reference_start + OFF + 1          # 1-based
                if lo <= ps <= hi:
                    counts[ps] = counts.get(ps, 0) + 1
    return counts, len(bams)


panels = [("MT-RNR2", "humanin ORF", humanin())]
for g in ("MALAT1", "PRKCQ-AS1"):
    o = best_orf(g)
    panels.append((g, f"RiboCode ORF, p = {o[0]:.4f}", o[:5]))

fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 7.8), facecolor=SURF)
record = {"read_length": LEN, "psite_offset": OFF, "panels": []}
for ax, (gene, label, (pv, tid, ts, te, aa)) in zip(axes, panels):
    lo, hi = ts - FLANK, te + FLANK
    c, nlib = psites(tid, lo, hi)
    xs = list(range(lo, hi + 1))
    fr = {x: (x - ts) % 3 for x in xs}
    inside = [x for x in xs if ts <= x <= te - 3]
    tot = sum(c.get(x, 0) for x in inside) or 1
    share = {k: sum(c.get(x, 0) for x in inside if fr[x] == k) / tot for k in range(3)}
    ax.set_facecolor(SURF)
    ax.axvspan(ts, te, color="#e9e8e3", lw=0, zorder=0)
    for k in range(3):
        xk = [x for x in xs if fr[x] == k and c.get(x, 0)]
        ax.vlines(xk, 0, [c[x] for x in xk], color=COL[k], lw=1.6, zorder=2, label=f"frame {k}")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, max(c.values() or [1]) * 1.15)
    fs = ", ".join(f"{100 * share[k]:.0f}%" for k in range(3))
    ax.set_title(f"{gene}, {label}, {len(aa)} aa; in-ORF P-sites by frame: {fs}",
                 loc="left", fontsize=8.5, color=INK)
    ax.set_ylabel("P-sites", fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c1")
    record["panels"].append({"gene": gene, "transcript": tid, "orf_tstart": ts, "orf_tstop": te,
                             "ribocode_p": pv, "aa": aa, "libraries": nlib,
                             "psites_in_orf": sum(c.get(x, 0) for x in inside),
                             "frame_share_in_orf": {str(k): round(v, 3) for k, v in share.items()},
                             "counts": {str(k): v for k, v in sorted(c.items())}})
axes[-1].set_xlabel("Position on transcript (nt); shaded: ORF, start to stop codon", fontsize=8, color=MUTED)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False, labelcolor=INK,
           title="P-site frame, counted from the ORF start codon", title_fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ("png", "pdf"):
    fig.savefig(f"{R}/fig_e8_psites.{ext}", dpi=300, facecolor=SURF)
json.dump(record, open(f"{R}/fig_e8_psites.json", "w"), indent=1)
for p in record["panels"]:
    print(p["gene"], p["transcript"], p["orf_tstart"], p["orf_tstop"], p["psites_in_orf"], p["frame_share_in_orf"])
