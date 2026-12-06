"""E5 of the micropeptides plan: how many short ORFs does a transcript carry,
against what its length and composition predict?

Many ORFs of 10 to 100 codons arise by chance, so "this lncRNA has a predicted
sORF" means nothing on its own. For each transcript this counts sORFs on the
sense strand in all three frames and compares the count with dinucleotide-
preserving shuffles of the same sequence (Altschul and Erickson 1985), which
keep length, GC content and every dinucleotide frequency.

An ORF here is the longest reading frame ending at an in-frame stop: the most
upstream start codon after the previous in-frame stop. Two start sets are
counted separately: AUG only, and any of AUG, CUG, GUG, UUG.

Transcripts scored: every transcript of every gene that is not protein-coding,
plus the Ensembl canonical transcript of each protein-coding gene as a
reference group. The candidate and null sets of E1 and E2 are subsets, picked
later, so this run does not wait for them.

Resumable: work is cut into chunks, each written to its own file, and a chunk
already on disk is skipped. Run:
    python3 sorf_random_orf_background.py GTF.gz TRANSCRIPTS.fa.gz OUTDIR [n_shuffles] [procs]
Standard library only.
"""
import gzip, json, os, random, statistics, sys, time, zlib
from multiprocessing import Pool

MIN_CODONS, MAX_CODONS = 10, 100
STOPS = {"TAA", "TAG", "TGA"}
AUG = {"ATG"}
ANY = {"ATG", "CTG", "GTG", "TTG"}
CHUNK = 500


def dinuc_shuffle(seq, rng):
    """Uniform random sequence with the same dinucleotide counts, first and last
    letter (Altschul and Erickson 1985, via a random Eulerian path)."""
    n = len(seq)
    if n < 3:
        return seq
    edges = {}
    for a, b in zip(seq, seq[1:]):
        edges.setdefault(a, []).append(b)
    last = seq[-1]
    verts = [v for v in edges if v != last]
    while True:  # pick a last exit for every vertex so they form a tree into `last`
        exit_ = {v: rng.randrange(len(edges[v])) for v in verts}
        ok = True
        for v in verts:
            seen, u = set(), v
            while u != last:
                if u in seen:
                    ok = False
                    break
                seen.add(u)
                u = edges[u][exit_[u]]
            if not ok:
                break
        if ok:
            break
    order = {}
    for v, outs in edges.items():
        outs = list(outs)
        if v in exit_:
            keep = outs.pop(exit_[v])
            rng.shuffle(outs)
            outs.append(keep)
        else:
            rng.shuffle(outs)
        order[v] = outs
    ptr = dict.fromkeys(order, 0)
    out, cur = [seq[0]], seq[0]
    for _ in range(n - 1):
        nxt = order[cur][ptr[cur]]
        ptr[cur] += 1
        out.append(nxt)
        cur = nxt
    return "".join(out)


def count_sorfs(seq):
    """(n AUG sORFs, n any-start sORFs, longest any-start ORF in codons)."""
    n_aug = n_any = longest = 0
    for f in range(3):
        s_aug = s_any = -1
        for i in range(f, len(seq) - 2, 3):
            c = seq[i:i + 3]
            if c in STOPS:
                for s, which in ((s_aug, 0), (s_any, 1)):
                    if s >= 0:
                        L = (i - s) // 3
                        if MIN_CODONS <= L <= MAX_CODONS:
                            if which:
                                n_any += 1
                            else:
                                n_aug += 1
                        if which and L > longest:
                            longest = L
                s_aug = s_any = -1
            else:
                if s_any < 0 and c in ANY:
                    s_any = i
                if s_aug < 0 and c in AUG:
                    s_aug = i
    return n_aug, n_any, longest


def score(item, n_shuf):
    tid, meta, seq = item
    seq = seq.upper().replace("U", "T")
    a, b, longest = count_sorfs(seq)
    rng = random.Random(zlib.crc32(tid.encode()))
    sa, sb = [], []
    for _ in range(n_shuf):
        x, y, _l = count_sorfs(dinuc_shuffle(seq, rng))
        sa.append(x)
        sb.append(y)
    gc = (seq.count("G") + seq.count("C")) / max(len(seq), 1)

    def summ(obs, null):
        mu = statistics.fmean(null)
        sd = statistics.pstdev(null)
        p = (1 + sum(v >= obs for v in null)) / (1 + len(null))
        return [obs, round(mu, 3), round(sd, 3), round(p, 4)]

    return [tid, *meta, len(seq), round(gc, 4), longest, *summ(a, sa), *summ(b, sb)]


COLS = ["transcript_id", "gene_id", "gene_name", "gene_type", "transcript_type",
        "canonical", "length", "gc", "longest_orf_codons",
        "aug_obs", "aug_null_mean", "aug_null_sd", "aug_p_ge",
        "any_obs", "any_null_mean", "any_null_sd", "any_p_ge"]


def read_gtf(path):
    keep = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[2] != "transcript":
                continue
            att = p[8]

            def g(k):
                i = att.find(k + ' "')
                return att[i + len(k) + 2: att.find('"', i + len(k) + 2)] if i >= 0 else ""
            canon = 'tag "Ensembl_canonical"' in att
            gtype = g("gene_type")
            if gtype == "protein_coding" and not canon:
                continue
            tid = g("transcript_id")
            keep[tid] = [g("gene_id"), g("gene_name"), gtype, g("transcript_type"), int(canon)]
    return keep


def read_fasta(path, keep):
    tid, buf = None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if tid in keep:
                    yield tid, keep[tid], "".join(buf)
                tid, buf = line[1:].split("|")[0].strip(), []
            else:
                buf.append(line.strip())
    if tid in keep:
        yield tid, keep[tid], "".join(buf)


def run_chunk(args):
    k, items, n_shuf, outdir = args
    path = os.path.join(outdir, f"chunk_{k:04d}.tsv")
    if os.path.exists(path):
        return k, 0
    rows = [score(it, n_shuf) for it in items]
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    os.replace(tmp, path)
    return k, len(rows)


def main():
    gtf, fa, outdir = sys.argv[1:4]
    n_shuf = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else max(1, os.cpu_count() - 1)
    cdir = os.path.join(outdir, "e5_chunks")
    os.makedirs(cdir, exist_ok=True)
    t0 = time.time()
    keep = read_gtf(gtf)
    items = sorted(read_fasta(fa, keep), key=lambda x: x[0])
    print(f"{len(keep):,} transcripts selected, {len(items):,} with sequence, "
          f"{sum(len(x[2]) for x in items)/1e6:.1f} Mb, {n_shuf} shuffles, {procs} procs",
          flush=True)
    chunks = [(k, items[i:i + CHUNK], n_shuf, cdir)
              for k, i in enumerate(range(0, len(items), CHUNK))]
    done = 0
    with Pool(procs) as pool:
        for k, n in pool.imap_unordered(run_chunk, chunks):
            done += 1
            print(f"[{time.time()-t0:7.0f}s] chunk {k} ({n} rows), {done}/{len(chunks)}", flush=True)
    out = os.path.join(outdir, "sorf_random_orf_background.tsv.gz")
    n = 0
    with gzip.open(out, "wt") as fh:
        fh.write("\t".join(COLS) + "\n")
        for k in range(len(chunks)):
            with open(os.path.join(cdir, f"chunk_{k:04d}.tsv")) as c:
                for line in c:
                    fh.write(line)
                    n += 1
    meta = {"task": "E5 random-ORF background", "gtf": os.path.basename(gtf),
            "fasta": os.path.basename(fa), "n_transcripts": n, "n_shuffles": n_shuf,
            "orf_codons": [MIN_CODONS, MAX_CODONS], "starts_any": sorted(ANY),
            "selection": "all transcripts of non-protein-coding genes, plus the "
                         "Ensembl canonical transcript of each protein-coding gene",
            "shuffle": "dinucleotide-preserving (Altschul and Erickson 1985), "
                       "seeded by crc32 of the transcript id",
            "p_ge": "(1 + shuffles with count >= observed) / (1 + shuffles)",
            "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(outdir, "sorf_random_orf_background.json"), "w"), indent=2)
    print(f"wrote {out}: {n:,} rows in {time.time()-t0:.0f}s", flush=True)
    if n != len(items):
        sys.exit(f"ABORT: {n} rows written for {len(items)} transcripts")


if __name__ == "__main__":
    main()
