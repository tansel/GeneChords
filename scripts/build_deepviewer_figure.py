"""Render the DeepViewer figure for the cancer paper from the bortezomib payload.

The figure makes one argument in two rows. The top row is the static view every
heat map offers: two class means and their difference. The bottom row is what
animating single pairings adds, and why it was worth building.

Panel d is one pairing, which is mostly noise. Panel e counts, for every gene,
the fraction of pairings in which the treated cell exceeds the control. Panel f
compares that count to the gene's univariate AUC.

The comparison is the point and it cuts both ways. The two are the same quantity
in the limit, because a gene's AUC is by definition the probability that a random
treated cell exceeds a random control. But a viewer can only animate the frames it
carries, here 576 pairings from 24 cells a side, and at that sample size the
estimate is noisy: r = 0.44. So the pane points at the right question and cannot
answer it. That is why the consistency analysis was computed from the identity
rather than counted off the screen.

Values come from the published payload rather than being recomputed, so the
figure shows what the tool shows. Pixel j carries feature perm[j].

Run: python3 scripts/build_deepviewer_figure.py
Out: paper/figures/CFig9_deepviewer.png and .pdf
"""
import base64, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("viewer/bortezomib_payload.json"))
side, nf = d["side"], d["n_features"]
perm = np.frombuffer(base64.b64decode(d["perm"]), dtype=np.int32)
ctl, trt = d["class_names"]


def grid(vec):
    img = np.full(side * side, np.nan)
    img[: len(perm)] = np.asarray(vec, float)[perm]
    return img.reshape(side, side)


u8 = lambda k: np.frombuffer(base64.b64decode(d[k]), np.uint8).astype(float)
f32 = lambda k: np.frombuffer(base64.b64decode(d[k]), np.float32).astype(float)
dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).astype(float)

mean_a, mean_b = u8("mean_a"), u8("mean_b")
delta, auc = f32("delta_exact"), f32("auc_exact")
fa = np.array([dec(s) for s in d["frames_a"]])
fb = np.array([dec(s) for s in d["frames_b"]])

# every treated frame against every control frame: the pairings the pane animates
wins = np.zeros(nf); ties = np.zeros(nf); n = 0
for i in range(len(fb)):
    gt = fb[i][None, :] > fa
    eq = fb[i][None, :] == fa
    wins += gt.sum(0); ties += eq.sum(0); n += len(fa)
consistency = (wins + 0.5 * ties) / n          # empirical P(treated > control)

fig, ax = plt.subplots(2, 3, figsize=(12.6, 8.6))
dmax = np.percentile(np.abs(delta), 99.5)

im = ax[0, 0].imshow(grid(mean_a), cmap="magma", interpolation="nearest")
ax[0, 0].set_title(f"a   mean, {ctl}\n     n = {d['n_class'][0]:,} cells", fontsize=9, loc="left")
fig.colorbar(im, ax=ax[0, 0], fraction=0.046, shrink=0.85)

im = ax[0, 1].imshow(grid(mean_b), cmap="magma", interpolation="nearest")
ax[0, 1].set_title(f"b   mean, {trt}\n     n = {d['n_class'][1]:,} cells", fontsize=9, loc="left")
fig.colorbar(im, ax=ax[0, 1], fraction=0.046, shrink=0.85)

im = ax[0, 2].imshow(grid(delta), cmap="coolwarm", vmin=-dmax, vmax=dmax, interpolation="nearest")
ax[0, 2].set_title("c   mean difference\n     averaged over every cell", fontsize=9, loc="left")
fig.colorbar(im, ax=ax[0, 2], fraction=0.046, shrink=0.85)

one = fb[0] - fa[0]
lim = np.percentile(np.abs(one), 99.5)
im = ax[1, 0].imshow(grid(one), cmap="coolwarm", vmin=-lim, vmax=lim, interpolation="nearest")
ax[1, 0].set_title("d   one pairing\n     a single treated cell minus a single control", fontsize=9, loc="left")
fig.colorbar(im, ax=ax[1, 0], fraction=0.046, shrink=0.85)

im = ax[1, 1].imshow(grid(consistency), cmap="coolwarm", vmin=0.2, vmax=0.8, interpolation="nearest")
ax[1, 1].set_title(f"e   consistency across {n:,} pairings\n     fraction in which treated exceeds control", fontsize=9, loc="left")
fig.colorbar(im, ax=ax[1, 1], fraction=0.046, shrink=0.85)

for a in ax.ravel()[:5]:
    a.set_xticks([]); a.set_yticks([])

keep = np.isfinite(auc) & np.isfinite(consistency)
r = np.corrcoef(consistency[keep], auc[keep])[0, 1]
ax[1, 2].scatter(auc[keep], consistency[keep], s=1, alpha=0.06, color="#33447a", rasterized=True)
ax[1, 2].plot([0, 1], [0, 1], color="crimson", lw=1, ls="--")
ax[1, 2].set_xlabel("univariate AUC of that gene", fontsize=9)
ax[1, 2].set_ylabel("consistency from panel e", fontsize=9)
ax[1, 2].set_title(f"f   the pane estimates the AUC, and does so noisily\n     r = {r:.2f} from {n:,} pairings; dashed line is the exact identity", fontsize=9, loc="left")
ax[1, 2].set_xlim(0, 1); ax[1, 2].set_ylim(0, 1); ax[1, 2].tick_params(labelsize=8)

fig.text(0.5, 0.012,
         "One pixel is one gene, on the arrangement the model saw, and the value of a pixel does not depend on where it is drawn.\n"
         "Panel d is what a single pairing looks like: mostly cell-to-cell variation and dropout. Panel e is what animating them accumulates.\n"
         "In the limit that quantity is the gene's univariate AUC exactly, but 576 pairings estimate it only roughly (panel f), which is why the "
         "consistency analysis\nwas computed from the identity rather than read off the screen. The tool locates the question; it does not settle it.",
         ha="center", fontsize=8)
fig.tight_layout(rect=[0, 0.055, 1, 0.99])
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/CFig9_deepviewer.{ext}", dpi=200)
print("wrote paper/figures/CFig9_deepviewer.png and .pdf")
print(f"  {nf:,} features, {side}x{side} canvas, {n:,} pairings")
print(f"  consistency vs univariate AUC: r = {r:.4f}")
print(f"  genes with AUC > 0.70: {(auc > 0.70).sum():,}; max {auc.max():.3f}")
