"""E10 post hoc, not pre-registered: is the T-cell upstream-ORF excess an expression effect?

Ribo-seq ORF calls depend on read depth over the ORF, so the most abundant mRNAs in
the source studies are the easiest places to find one. E10 matched on expression
quintile, and the CD4+ memory chord sits in the top 1% of expression. This reruns
the E10 sets with expression matched on finer bins (20, 50, 100 quantiles), keeping
the UTR strata. Output: results/sorf/sorf_utr_posthoc_expr.json.
"""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sorf_utr_lookup as m  # noqa: E402



def sets():
    e10a = json.load(open(f"{m.GC}/results/tahoe/tahoe_coding_members.json"))
    cu = [c["gene"] for c in e10a["candidates"]]
    cexpr = {c["gene"]: c["mean_lognorm"] for c in e10a["candidates"]}
    A = f"{m.GC}/results/attribution_de"
    top = [r["gene"] for r in json.load(open(f"{A}/cd4_memory_vs_rest.json"))["top_genes"]]
    texpr = {}
    with open(f"{A}/cd4_memory_vs_rest_all_genes.csv") as fh:
        for r in csv.DictReader(fh):
            v = (float(r["mean_memory"]) + float(r["mean_rest"])) / 2
            if v > 0:
                texpr[r["gene"]] = v
    return {"cancer_k60_2of3": (e10a["primary_k60_2of3"], cu, cexpr),
            "cancer_k180_2of3": (e10a["secondary_k180_2of3"], cu, cexpr),
            "tcell_cd4mem_top60": (top, list(texpr), texpr)}


orig = m.e4.quantile_bins
out = {"note": "post hoc, not pre-registered", "runs": {}}
for q in (5, 20, 50, 100):
    m.e4.quantile_bins = lambda vals, k, q=q: orig(vals, q if k == 5 else k)
    res = {}
    for name, args in sets().items():
        r = m.run_set(f"{name} expr q{q}", *args)
        res[name] = {"endpoints": r["endpoints"], "match_level_counts": r["match_level_counts"]}
    out["runs"][f"expr_q{q}"] = res
m.e4.quantile_bins = orig
json.dump(out, open(f"{m.R}/sorf_utr_posthoc_expr.json", "w"), indent=1)
m.log("wrote sorf_utr_posthoc_expr.json")
