"""Does attribution on a dense backbone recover the interferon-stimulated genes?

Two things prompted this. The paper describes Figure 2's right panel as "the
strongest shared-gene markers from attribution", but c5_kang_analysis.py ranks
those genes by univariate effect size, mean(stim) minus mean(ctrl). No attribution
was ever run on this contrast. And attribution over an imagified representation
fails a randomisation check on convolutional backbones, so if the claim is to be
made at all it has to be made on a backbone where attribution survives that check.

This fits DeepMapper on the shared genes only, attributes with saliency and
occlusion, runs the randomisation check on this contrast rather than borrowing it,
and asks how many canonical interferon-stimulated genes appear in the top 30. The
effect-size ranking is computed alongside as the comparator.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/c5_kang/kang_dense_attribution.py
Out: results/attribution_de/kang_dense_attribution.json
"""
from __future__ import annotations
import gzip, io, json, os, sys, tarfile, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from scipy.io import mmread
from scipy.stats import spearmanr
from attribution_sanity import build_images, device_of, compare, SEED, TOP_K
from attribution_methods_dense import fit, attribute, auc_of

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("KANG_DATA",
    "/Users/tansel/Dev/Bloodbank/ECDAD-Meta/projects/deepmapper/bench/c5_kang/data")
RAW = os.path.join(D, "GSE96583_RAW.tar")
OUT = os.path.join(HERE, "..", "..", "results", "attribution_de")
KIND = os.environ.get("K_KIND", "mlp")
ISG = {"ISG15","IFI6","IFIT1","IFIT3","MX1","MX2","OAS1","OAS2","RSAD2","ISG20","IRF7","STAT1",
       "IFI44","IFI44L","LY6E","IFITM3","TNFSF10","CXCL10","GBP1","APOBEC3A"}
# the broader definition the paper also quotes
ISG_BROAD = ISG | {"OASL","BST2","PLSCR1","UBE2L6","EPSTI1","IFI35","IFIH1","XAF1","SAMD9","SAMD9L",
                   "HERC5","HERC6","DDX58","DDX60","PARP9","PARP14","SP100","SP110","TRIM22","EIF2AK2"}


def load_lane(mtx, bc):
    with tarfile.open(RAW) as t:
        M = mmread(io.BytesIO(gzip.decompress(t.extractfile(mtx).read())))
    return np.asarray(M.todense(), dtype=np.float32).T


def main():
    dev, adev = device_of()
    sym = pd.read_csv(os.path.join(D, "GSE96583_batch2.genes.tsv.gz"), sep="\t",
                      header=None).iloc[:, 1].astype(str).to_numpy()
    Xc = load_lane("GSM2560248_2.1.mtx.gz", "GSM2560248_barcodes.tsv.gz")
    Xs = load_lane("GSM2560249_2.2.mtx.gz", "GSM2560249_barcodes.tsv.gz")
    rng = np.random.default_rng(0); n = 2000
    Xc = Xc[rng.choice(len(Xc), min(n, len(Xc)), replace=False)]
    Xs = Xs[rng.choice(len(Xs), min(n, len(Xs)), replace=False)]
    det_c, det_s = (Xc > 0).mean(0), (Xs > 0).mean(0)
    shared = (det_c >= 0.10) & (det_s >= 0.10)

    X = np.vstack([Xc, Xs]); y = np.r_[np.zeros(len(Xc)), np.ones(len(Xs))].astype(np.int64)
    lib = X.sum(1, keepdims=True); lib[lib == 0] = 1
    Xn = np.log1p(X / lib * 1e6).astype(np.float32)[:, shared]
    genes = sym[shared]; nf = Xn.shape[1]
    print(f"device {dev}; {len(y)} cells, {nf} shared genes "
          f"({sum(g in ISG for g in genes)} canonical ISGs among them)", flush=True)

    r2 = np.random.default_rng(SEED); idx = r2.permutation(len(y)); cut = int(0.75*len(y))
    tr = torch.tensor(np.sort(idx[:cut])); te = torch.tensor(np.sort(idx[cut:]))
    Xt, perm = build_images(Xn, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    mimg = Xt[tr].mean(dim=0, keepdim=True)

    ref  = fit(KIND, Xt, yt, tr, nf, dev)
    auc  = auc_of(ref, Xt, yt, te, dev)
    ctrl = fit(KIND, Xt, yt, tr, nf, dev, seed=SEED+101)
    yp   = torch.tensor(np.random.default_rng(SEED).permutation(y), dtype=torch.int64)
    lab  = fit(KIND, Xt, yp, tr, nf, dev)
    print(f"reference AUC on cells never fitted on: {auc:.4f}", flush=True)

    eff = Xn[y == 1].mean(0) - Xn[y == 0].mean(0)
    out = {"backbone": KIND, "n_cells": int(len(y)), "n_shared_genes": int(nf),
           "reference_auc": round(auc, 4), "methods": {}}
    top_eff = np.argsort(-np.abs(eff))[:30]
    out["effect_size_top30"] = [str(g) for g in genes[top_eff]]
    out["effect_size_isg_in_top30"] = int(sum(g in ISG for g in genes[top_eff]))
    out["effect_size_isg_broad_in_top30"] = int(sum(g in ISG_BROAD for g in genes[top_eff]))
    print(f"effect size (what the paper actually plotted): "
          f"{out['effect_size_isg_in_top30']}/30 canonical, "
          f"{out['effect_size_isg_broad_in_top30']}/30 broad", flush=True)

    print(f"\n{'method':26s} {'ctrlJ':>6s} {'lblJ':>6s} {'ratio':>6s} {'ISG/30':>7s} {'broad/30':>9s} {'rho vs eff':>11s}")
    for label, meth, bl in [("saliency","saliency",None), ("occlusion","occlusion",None),
                            ("integrated_gradients_zero","integrated_gradients","zero")]:
        A0 = attribute(ref,  Xt, yt, te[:128], perm, nf, adev, meth, bl, mimg)
        Ac = attribute(ctrl, Xt, yt, te[:128], perm, nf, adev, meth, bl, mimg)
        Al = attribute(lab,  Xt, yp, te[:128], perm, nf, adev, meth, bl, mimg)
        jk = f"top{TOP_K}_jaccard"
        c, l = compare(A0, Ac), compare(A0, Al)
        ratio = c[jk]/l[jk] if l[jk] > 0 else None
        top = np.argsort(-np.abs(A0))[:30]
        n_isg = int(sum(g in ISG for g in genes[top]))
        n_br  = int(sum(g in ISG_BROAD for g in genes[top]))
        rho = float(spearmanr(np.abs(A0), np.abs(eff)).statistic)
        out["methods"][label] = {
            "randomisation": {"control_jaccard": c[jk], "shuffled_jaccard": l[jk],
                              "ratio": round(ratio,2) if ratio else None},
            "isg_canonical_in_top30": n_isg, "isg_broad_in_top30": n_br,
            "spearman_vs_effect_size": round(rho, 4),
            "top15": [str(g) for g in genes[top[:15]]]}
        print(f"{label:26s} {c[jk]:6.3f} {l[jk]:6.3f} "
              f"{(str(round(ratio,2)) if ratio else 'inf'):>6s} {n_isg:7d} {n_br:9d} {rho:11.4f}", flush=True)
        print(f"     top15: {', '.join(str(g) for g in genes[top[:15]])}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "kang_dense_attribution.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {os.path.join(OUT,'kang_dense_attribution.json')}")


if __name__ == "__main__":
    main()
