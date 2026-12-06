import gzip, re, json
d = json.load(open("/tmp/sw480_len_expr.json"))
rows = [r for r in d["rows"] if r["tpm"] >= 2]
genes = {}
for l in gzip.open("/media/tansel/SSDExtea/riboseq/ref/gencode.v45.primary_assembly.annotation.gtf.gz", "rt"):
    if l[0] == "#": continue
    f = l.split("\t")
    if f[2] != "gene": continue
    gid = re.search('gene_id "([^"]+)"', f[8]).group(1).split(".")[0]
    gn = re.search('gene_name "([^"]+)"', f[8]).group(1)
    gt = re.search('gene_type "([^"]+)"', f[8]).group(1)
    genes[gid] = (f[0], int(f[3]), int(f[4]), f[6], gn, gt)
byname = {v[4]: k for k, v in genes.items()}
out = []
for r in rows:
    gid = r["gene"] if r["gene"].startswith("ENSG") else byname[r["gene"]]
    c, s, e, st, gn, gt = genes[gid]
    near = sorted(((min(abs(v[1]-e), abs(s-v[2])) if not (v[1] <= e and s <= v[2]) else 0, v[4], v[5], v[3])
                   for k, v in genes.items() if v[0] == c and k != gid and v[1] < e + 50000 and v[2] > s - 50000
                   and v[5] in ("protein_coding", "lncRNA", "snoRNA", "miRNA", "snRNA")), key=lambda x: x[0])[:4]
    out.append(dict(cls=r["cls"], gene=r["gene"], name=gn, type=gt, loc=f"{c}:{s}-{e}{st}", tpm=r["tpm"],
                    dom_len=r["dom_len"], orf=f"{r['orf_aa_min']}-{r['orf_aa_max']}",
                    near=[f"{n}({t},{x},{'ov' if dd == 0 else dd})" for dd, n, t, x in near]))
json.dump(out, open("/tmp/undoc.json", "w"), indent=1)
