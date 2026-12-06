"""E8 post-hoc sensitivity S1: does the E8 excess survive matching on snoRNA hosting?

Written on 5 November 2026, after the E8 results were read (see PREREG.md, "Post-hoc
sensitivity S1"). It is a check on a result already seen and is reported as such.

snoRNA hosts are the HGNC gene group "Small nucleolar RNA non-coding host genes"
(current and previous symbols, frozen in results/sorf/snorna_hosts_hgnc.json), so
LRRC75A-AS1, a previous symbol of SNHG29, counts as a host.

Two variants, each for CD8 (50% gate, amendment 4c) and SW480, with everything else as
in e8_tests.py (RiboCode calls, expression from the cohort's own RNA-seq, 10,000 draws,
seed 20261021):
  S1a  host status added to every matching stratum: expression quintile, length tercile,
       biotype class and host; widening drops length, then expression, and never host.
  S1b  every snoRNA host removed from candidates and pool, then the E4 null unchanged.

Run on gpucampus1 in the riboseq env, from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/riboseq_e8/e8_snohost_posthoc.py
Out: results/sorf/sorf_e8_snohost_posthoc.json
"""
import json, random, statistics, sys
from collections import defaultdict

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords/bench/independent_validation/riboseq_e8")
import e8_tests as E  # parses GENCODE v45 on import; main() is not run

OUT = f"{E.R}/sorf_e8_snohost_posthoc.json"
H = json.load(open(f"{E.R}/snorna_hosts_hgnc.json"))
HOSTS = {s.upper() for s in H["symbols"] + H["previous_symbols"]}


def is_host(g):
    return g.upper() in HOSTS


def run_matched(name, cands, universe, btype, endpoint, gexpr):
    """S1a: E4 matching with host status as an extra key at every level."""
    genes, unmapped = {}, []
    for g in universe:
        ids = sorted(E.to_ids(g))
        if not ids:
            unmapped.append(g)
            continue
        genes[g] = {"hit": any(endpoint(i) for i in ids), "host": is_host(g),
                    "expr": max(gexpr.get(i, 0.0) for i in ids),
                    "len": next((E.length[i] for i in ids if i in E.length), None)}
    cset = [g for g in cands if g in genes]
    pool = [g for g in genes if g not in set(cands)]
    eb = E.quantile_bins({g: genes[g]["expr"] for g in genes}, 5)
    lb = E.quantile_bins({g: genes[g]["len"] for g in genes}, 3)
    keys = lambda g: [(eb[g], lb[g], btype.get(g), genes[g]["host"]), (eb[g], lb[g], genes[g]["host"]),
                      (eb[g], genes[g]["host"]), (genes[g]["host"],)]
    strata = defaultdict(lambda: defaultdict(list))
    for g in pool:
        for lvl, k in enumerate(keys(g)):
            strata[lvl][k].append(g)
    match_pool, widen = {}, [0, 0, 0, 0, 0]
    for g in cset:
        for lvl, k in enumerate(keys(g)):
            if strata[lvl].get(k):
                match_pool[g] = strata[lvl][k]
                widen[lvl] += 1
                break
        else:
            match_pool[g] = pool
            widen[4] += 1
    hit = lambda g: genes[g]["hit"]
    obs = sum(hit(g) for g in cset) / len(cset)
    rng = random.Random(E.SEED)
    null = sorted(sum(hit(rng.choice(match_pool[g])) for g in cset) / len(cset) for _ in range(E.N_DRAWS))
    mu = statistics.fmean(null)
    ge = (1 + sum(x >= obs for x in null)) / (1 + E.N_DRAWS)
    le = (1 + sum(x <= obs for x in null)) / (1 + E.N_DRAWS)
    lo, hi = null[int(0.025 * E.N_DRAWS)], null[int(0.975 * E.N_DRAWS) - 1]
    out = {"n_candidates_mapped": len(cset), "n_pool": len(pool),
           "hosts_in_candidates": sorted(g for g in cset if genes[g]["host"]),
           "hosts_in_pool": sum(genes[g]["host"] for g in pool),
           "match_level_counts": dict(zip(["expr+length+biotype+host", "expr+length+host", "expr+host",
                                           "host only", "whole pool"], widen)),
           "observed": round(obs, 4), "n_observed": sum(hit(g) for g in cset),
           "null_mean": round(mu, 4), "null_central95": [round(lo, 4), round(hi, 4)],
           "ratio": round(obs / mu, 3) if mu else None, "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4),
           "inside_central95": lo <= obs <= hi, "candidates_hit": sorted(g for g in cset if hit(g))}
    E.log(f"   S1a {name}: {out['n_observed']}/{len(cset)} = {obs:.3f} vs null {mu:.3f} [{lo:.3f}, {hi:.3f}] "
          f"p={out['p_two_sided']}; widened {widen}")
    return out


def main():
    res = {"task": "E8 post-hoc sensitivity S1: matching on snoRNA hosting (written after the E8 result)",
           "prereg": "results/sorf/PREREG.md, post-hoc sensitivity S1", "host_source": H["source"],
           "n_draws": E.N_DRAWS, "seed": E.SEED, "cohorts": {}}
    for c in ("cd8", "sw480"):
        cfg = E.COHORTS[c]
        E.log(f"cohort {c}")
        calls = E.ribocode_calls(cfg["ribocode"])
        gexpr, _ = E.expression(cfg["rna"])
        tr = lambda i: E.translated(i, calls)
        if c == "cd8":
            e2 = json.load(open(f"{E.R}/tcell_lncrna_candidates.json"))
            uni = [g for g in e2["universe"] if g not in E.RECLASSIFIED]
            cands, bt = e2["primary_set_2of3"], {g: "lncRNA" for g in uni}
        else:
            e1 = json.load(open(f"{E.GC}/results/tahoe_noncoding_members.json"))
            uni = [x["gene"] for x in e1["candidates"]]
            cands = e1["primary_set_2of3"]
            bt = {x["gene"]: ("lncRNA" if x["biotype"] == "lncRNA" else "other") for x in e1["candidates"]}
        s1a = run_matched(c, cands, uni, bt, tr, gexpr)
        keep = [g for g in uni if not is_host(g)]
        s1b = E.run_set(f"S1b {c}, hosts removed", [g for g in cands if not is_host(g)], keep,
                        {g: bt.get(g) for g in keep}, tr, gexpr)
        s1b["hosts_removed"] = sorted(g for g in uni if is_host(g))
        res["cohorts"][c] = {"S1a_matched_on_host": s1a, "S1b_hosts_removed": s1b}
        json.dump(res, open(OUT, "w"), indent=1)
    E.log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
