#!/usr/bin/env bash
# E8 secondary caller: ribotricer on the CD8 and SW480 pooled genome BAMs.
# Settings fixed in results/sorf/PREREG.md ("E8 secondary: ribotricer settings", 5 November 2026).
# Run on gpucampus1 in tmux; writes under /media/tansel/SSDExtea/riboseq/ribotricer.
set -euo pipefail
ENV=~/miniconda3/envs/riboseq/bin
B=/media/tansel/SSDExtea/riboseq
O=$B/ribotricer
mkdir -p "$O"
cd "$O"

if [ ! -s v45_candidate_orfs.tsv ]; then
  echo "$(date) prepare-orfs"
  "$ENV/ribotricer" prepare-orfs --gtf "$B/ref/genes.gtf" --fasta "$B/ref/genome.fa" \
    --prefix v45 --min_orf_length 30 --start_codons ATG
fi

pool() {  # cohort, RiboCode config
  local c=$1 cfg=$2
  if [ ! -s "$c.pooled.bam.bai" ]; then
    grep -v '^#' "$cfg" | cut -f2 | sed 's#tx.final.bam#genome.final.bam#' > "$c.bams.txt"
    echo "$(date) merge $c: $(wc -l < "$c.bams.txt") BAMs"
    "$ENV/samtools" merge -f -@ 8 -b "$c.bams.txt" "$c.pooled.bam"
    "$ENV/samtools" index "$c.pooled.bam"
  fi
}
pool cd8 "$B/ribocode/cd8_ribo_f50/config.txt"
pool sw480 "$B/ribocode/sw480/config.txt"

echo "$(date) detect cd8"
"$ENV/ribotricer" detect-orfs --bam cd8.pooled.bam --ribotricer_index v45_candidate_orfs.tsv \
  --prefix cd8 --stranded yes --read_lengths 34 --psite_offsets 13
echo "$(date) detect sw480"
"$ENV/ribotricer" detect-orfs --bam sw480.pooled.bam --ribotricer_index v45_candidate_orfs.tsv \
  --prefix sw480 --stranded yes --read_lengths 29,30 --psite_offsets 12,12
echo "$(date) done"
touch done
