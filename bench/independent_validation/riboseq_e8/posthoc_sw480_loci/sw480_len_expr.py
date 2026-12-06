"""SW480 query genes: transcript lengths and expression (salmon, 8 RNA libraries), ORF lengths."""
import gzip, re, glob, json, statistics as st
R = "/media/tansel/SSDExtea/riboseq"
t2g, gname = {}, {}
for l in gzip.open(f"{R}/ref/gencode.v45.primary_assembly.annotation.gtf.gz", "rt"):
    if l[0] == "#": continue
    f = l.split("\t")
    if f[2] != "transcript": continue
    a = f[8]
    tid = re.search('transcript_id "([^"]+)"', a).group(1)
    gid = re.search('gene_id "([^"]+)"', a).group(1)
    gn = re.search('gene_name "([^"]+)"', a).group(1)
    t2g[tid] = gid; gname[gid] = gn
libs = sorted(glob.glob(f"{R}/salmon/sw480/*/quant.sf"))
tlen, ttpm = {}, {}
for p in libs:
    for l in open(p).read().splitlines()[1:]:
        n, L, _, tpm, _ = l.split("\t")
        tlen[n] = int(L); ttpm.setdefault(n, []).append(float(tpm))
tmean = {t: st.mean(v) for t, v in ttpm.items()}
gt = {}
for t, v in tmean.items():
    g = t2g.get(t)
    if g: gt.setdefault(g, []).append(t)
gtpm = {g: sum(tmean[t] for t in ts) for g, ts in gt.items()}
expressed = sorted(v for v in gtpm.values() if v > 0)
def pct(x): import bisect; return round(100 * bisect.bisect_left(expressed, x) / len(expressed), 1)
# query genes and ORFs
orfs = {}
seq = None
for l in open("/media/tansel/SSDExtea/e12/query/sw480_query.fa"):
    if l[0] == ">":
        h = l[1:].strip().split("|"); key = (h[2], h[3]); orfs.setdefault(key, [])
        cur = key
    else:
        orfs[cur].append(len(l.strip()))
key_by_name = {}
for g, n in gname.items(): key_by_name.setdefault(n, []).append(g)
rows = []
for (cls, gene), lens in orfs.items():
    if cls == "control": continue
    gids = [gene] if gene.startswith("ENSG") else key_by_name.get(gene, [])
    gids = [g2 for g in gids for g2 in gt if g2.split(".")[0] == g.split(".")[0]]
    if not gids: rows.append(dict(cls=cls, gene=gene, missing=True)); continue
    g = max(gids, key=lambda x: gtpm[x])
    ts = gt[g]; dom = max(ts, key=lambda t: tmean[t])
    w = sum(tmean[t] for t in ts)
    rows.append(dict(cls=cls, gene=gene, tpm=round(gtpm[g], 2), pct=pct(gtpm[g]),
        n_tx=len(ts), dom_len=tlen[dom], min_len=min(tlen[t] for t in ts), max_len=max(tlen[t] for t in ts),
        wlen=round(sum(tmean[t]*tlen[t] for t in ts)/w) if w else None,
        n_orf_seqs=len(lens), orf_aa_min=min(lens), orf_aa_max=max(lens)))
json.dump(dict(libraries=[p.split("/")[-2] for p in libs], expressed_genes=len(expressed),
               median_expressed_tpm=st.median(expressed), rows=rows), open("/tmp/sw480_len_expr.json", "w"), indent=1)
print(len(rows), "rows; median TPM of expressed genes", round(st.median(expressed), 2))
