"""CD8 effector/memory gene chord, same selection-bias-free protocol as gene_chord_honest.py (CD4 memory).

Contrast: CD8 cytotoxic (effector/memory) vs naive CD8 (CD45RA+). Question: does a distributed gene chord
define CD8 effector/memory the way it defines CD4 memory, and does it beat the best single marker on
held-out data? (The ribosomal-only signal carries this contrast only weakly, AUC ~0.66, so we expect a
NON-ribosomal cytotoxic chord.) For each seed: attribution + chord-gene selection + best-single selection
on the TRAIN split only; AUC on the held-out TEST. No selection leak.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 conda run --no-capture-output -n deepmapper python bench/gene_chord_cd8.py
Out: results/attribution_de/gene_chord_cd8.json
"""
from __future__ import annotations
import os, sys, json, time, re, warnings
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]; TOPK = 60
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)


def single_auc(x, y):
    a = roc_auc_score(y, x); return max(a, 1 - a)


def main():
    t0 = time.time()
    specs = [("data/pbmc/cytotoxic_t", "Cytotoxic"), ("data/pbmc/naive_cytotoxic", "NaiveCyto")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    y = (ds.y == ds.label_names.index("Cytotoxic")).astype(int)     # 1 = effector/memory CD8
    X = np.asarray(ds.X); genes = np.array([str(g) for g in ds.var_names])
    print(f"balanced {len(y)} CD8 cells, {X.shape[1]} genes ({time.time()-t0:.0f}s)", flush=True)

    chord_test, single_test, top_genes_all, ribo_frac = [], [], [], []
    for s in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=s)
        cfg = DeepMapperConfig(n_passes=3, epochs=25, top_k=Xtr.shape[1], seed=s, backbone=BackboneSpec(kind="cnn"))
        f = run(Xtr, ytr, cfg, feature_names=list(genes))           # attribution on TRAIN only
        top = [str(n) for n, _sc, _mi in f.ranking(TOPK)]
        gi = {g: i for i, g in enumerate(genes)}
        cols = [gi[g] for g in top]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr[:, cols], ytr)
        c_auc = roc_auc_score(yte, clf.decision_function(Xte[:, cols]))
        tr_aucs = [single_auc(Xtr[:, j], ytr) for j in cols]
        bestcol = cols[int(np.argmax(tr_aucs))]
        s_auc = single_auc(Xte[:, bestcol], yte)
        chord_test.append(c_auc); single_test.append(s_auc); top_genes_all.append(top)
        ribo_frac.append(float(np.mean([bool(RIBO.match(g)) for g in top])))
        print(f"  seed {s}: held-out chord AUC={c_auc:.3f}  best-single AUC={s_auc:.3f} "
              f"(gene {genes[bestcol]}); top10={top[:10]} ({time.time()-t0:.0f}s)", flush=True)

    ct = np.array(chord_test); st = np.array(single_test)
    # consensus top genes across seeds
    from collections import Counter
    cnt = Counter(g for tg in top_genes_all for g in tg)
    consensus = [g for g, c in cnt.most_common(20)]
    res = {"task": "cd8_cytotoxic_vs_naive", "topK": TOPK, "seeds": SEEDS, "protocol":
           "attribution + gene selection on TRAIN split; AUC on held-out TEST (no selection leak)",
           "held_out_chord_auc": {"mean": round(float(ct.mean()), 3), "sd": round(float(ct.std()), 3),
                                  "values": [round(float(v), 3) for v in ct]},
           "held_out_best_single_auc": {"mean": round(float(st.mean()), 3), "sd": round(float(st.std()), 3),
                                        "values": [round(float(v), 3) for v in st]},
           "ribosomal_fraction_of_chord": round(float(np.mean(ribo_frac)), 3),
           "consensus_top20_genes": consensus}
    json.dump(res, open(f"{OUT}/gene_chord_cd8.json", "w"), indent=2)
    print(f"\nCD8: held-out chord {res['held_out_chord_auc']['mean']}+/-{res['held_out_chord_auc']['sd']} "
          f"vs best single {res['held_out_best_single_auc']['mean']}; "
          f"ribosomal fraction of chord={res['ribosomal_fraction_of_chord']}; "
          f"consensus genes={consensus[:12]} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
