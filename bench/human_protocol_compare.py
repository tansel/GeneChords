"""Non-destructive check: does the human CD4 memory-vs-rest headline survive the
new plateau early-stopping protocol? Runs runner.run directly (does NOT call
run_experiment, so the committed results/cd4_memory_vs_rest figures are untouched)
and compares against the committed old metrics. Writes only to
results/_protocol_compare/.

  python bench/human_protocol_compare.py
"""
import json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pydeepmapper.io import load_10x_populations, Dataset
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run

CD4 = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
       ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]

def is_ribo(g):
    g = g.upper()
    if g.startswith("RPS6K"): return False
    return bool(re.match(r"^RP[LS]\d", g)) or g in {"RPLP0","RPLP1","RPLP2","RPSA","FAU"}

def ribo_frac_top40(F, genes):
    order = sorted(range(F.n_features), key=lambda i:-F.median_importance[i])
    top40 = [genes[i] for i in order[:40]]
    rp = [g for g in top40 if is_ribo(g)]
    return len(rp)/40, top40, rp, [genes[i] for i in order[:15]]

def main():
    print("loading CD4 (4 subsets, 500/class) ...", flush=True)
    ds = load_10x_populations(CD4, normalize=True, n_per_class=500, seed=0)
    mi = ds.label_names.index("Memory")
    y = (ds.y == mi).astype(np.int64)
    print(f"X {ds.X.shape}  Memory={int(y.sum())} Other={int((y==0).sum())}", flush=True)

    # NEW protocol: plateau early-stop (defaults: patience20, min40, val0.15), cap 250
    cfg = DeepMapperConfig(n_passes=2, epochs=250, batch_size=16,
                           backbone=BackboneSpec(kind="cnn"),
                           attribution="integrated_gradients", ig_internal_batch=16,
                           attribution_samples=64, lr=1e-3, seed=0)
    print("running NEW (early-stop) protocol ...", flush=True)
    F = run(ds.X, y, cfg, feature_names=ds.var_names)
    frac, top40, rp, top15 = ribo_frac_top40(F, ds.var_names)

    old = {}
    p = "results/cd4_memory_vs_rest/metrics.json"
    if os.path.exists(p):
        old = json.load(open(p))

    print("\n===== HUMAN memory-vs-rest: OLD (fixed) vs NEW (early-stop) =====")
    print(f"  OLD accuracy (committed): {old.get('accuracy')}   per-pass {old.get('per_pass_acc')}")
    print(f"  NEW accuracy:             {[round(x,3) for x in F.accuracies]}  mean {np.mean(F.accuracies):.3f}")
    print(f"  NEW stop epochs (plateau): {F.stop_epochs} (cap 250)")
    print(f"  NEW ribosomal top-40: {len(rp)}/40 = {frac:.0%}  (paper ~42.5%)")
    print(f"  NEW top-15: {', '.join(top15)}")

    out = "results/_protocol_compare/human_memory_vs_rest_earlystop.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"new_accuracies": F.accuracies, "new_mean_acc": float(np.mean(F.accuracies)),
               "new_stop_epochs": F.stop_epochs, "new_ribo_frac_top40": frac,
               "new_top15": top15, "new_rp_top40": rp,
               "old_accuracy": old.get("accuracy"), "old_per_pass": old.get("per_pass_acc"),
               "protocol": "early_stop patience20 min40 val0.15 cnn passes2 cap250"},
              open(out, "w"), indent=2)
    print("wrote", out)

if __name__ == "__main__":
    main()
