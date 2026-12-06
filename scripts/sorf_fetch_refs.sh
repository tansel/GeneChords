#!/usr/bin/env bash
# E3 of the micropeptides plan: fetch the reference data for the sORF lookup.
#
# Pinned to GENCODE v45, the release the TransCODE Ribo-seq ORF catalogues use.
# GENCODE v50 is fetched too, only to bridge gene symbols, because bioask.loci
# (which built the Tahoe biotype map) reads v50.
#
# Idempotent: wget -c resumes, finished files are skipped, and each file that
# has an MD5SUM line is checked. A failed download is logged and the script goes
# on to the next one. OpenProt 2.0 is not here: its site gave no direct download
# link on 21 October 2026, so the primary endpoint rests on TransCODE.
#
# Run: bash sorf_fetch_refs.sh [dest]   (default ~/Dev/GeneChords/data/sorf)
set -u
DEST=${1:-$HOME/Dev/GeneChords/data/sorf}
mkdir -p "$DEST"
cd "$DEST" || exit 1
E=https://ftp.ebi.ac.uk/pub/databases
G45=$E/gencode/Gencode_human/release_45
G50=$E/gencode/Gencode_human/release_50
RO=$E/gencode/riboseq_orfs
TC=$E/ensembl/riboseq/TransCODE_GENCODEv45_riboseqORF_catalog
fail=0

get() {  # get <url> <subdir>
    mkdir -p "$2"
    if wget -q -c -t 5 --timeout=60 -P "$2" "$1"; then
        echo "ok    $2/$(basename "$1")"
    else
        echo "FAIL  $1"; fail=$((fail + 1))
    fi
}

check_md5() {  # check_md5 <subdir> <md5 file name>
    ( cd "$1" && [ -f "$2" ] || exit 0
      for f in *; do
          line=$(grep -E "[ *]$f\$" "$2" 2>/dev/null) || continue
          echo "$line" | md5sum -c --quiet - && echo "md5   $1/$f" || echo "MD5 BAD $1/$f"
      done )
}

echo "== $(date) fetch into $DEST"
for f in gencode.v45.annotation.gtf.gz gencode.v45.transcripts.fa.gz \
         GRCh38.primary_assembly.genome.fa.gz MD5SUMS; do
    get "$G45/$f" gencode_v45
done
check_md5 gencode_v45 MD5SUMS
for f in gencode.v50.annotation.gtf.gz MD5SUMS; do get "$G50/$f" gencode_v50; done
check_md5 gencode_v50 MD5SUMS

# Ribo-seq ORF catalogues. Phase 1 (7,264 ORFs) carries the peptide support
# tiers from the TransCODE Nature paper; phase 2 is the larger v45 catalogue.
for phase in phase1 phase2 data; do
    for f in $(wget -q -O - "$RO/$phase/" | grep -oE 'href="[^"?/][^"?]*"' \
               | sed 's/href="//; s/"$//'); do
        get "$RO/$phase/$f" "riboseq_orfs/$phase"
    done
    check_md5 "riboseq_orfs/$phase" MD5SUM
done

# TransCODE Ribo-seq coverage tracks, for GenomeAtrium (E9), about 1.5 GB.
for f in $(wget -q -O - "$TC/hg38/" | grep -oE 'href="[^"?/][^"?]*"' \
           | sed 's/href="//; s/"$//'); do
    get "$TC/hg38/$f" transcode_hg38
done

echo "== $(date) done, $fail failed"
du -sh "$DEST"
exit $fail
