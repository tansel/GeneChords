#!/usr/bin/env bash
# PREREG amendment 4b: realign MM.1S Ribo-seq with STAR local alignment (5' soft clips),
# after stage 2 finishes, then run stage 3 on it. Output in aligned/mm1s_local.
set -uo pipefail
B=/media/tansel/SSDExtea/riboseq
export PATH=~/miniconda3/envs/riboseq/bin:$PATH
T=7; R=$B/ref; O=$B/aligned/mm1s_local
st() { echo "$(date '+%F %T') $*" | tee -a $B/status3.txt; }
until grep -q "stage 2 finished" $B/status2.txt; do sleep 120; done
for run in $(awk -F'\t' '$1=="mm1s" && $5 ~ /footprint/ {print $2}' $B/runs.tsv); do
  d=$O/$run; [ -f $d/done ] && continue; mkdir -p $d; L=$B/logs/stage2/$run.local
  cutadapt -j $T -q 20 -m 20 -M 45 -o $d/trim.fq $B/fastq/mm1s/${run}_1.fastq.gz > $L.cutadapt 2>&1
  bowtie2 -p $T -x $R/contam -U $d/trim.fq --un $d/clean.fq -S /dev/null 2> $L.bowtie2; rm -f $d/trim.fq
  STAR --runThreadN $T --genomeDir $R/star_v45_sparse2 --readFilesIn $d/clean.fq --outFileNamePrefix $d/ \
    --outFilterMultimapNmax 1 --outFilterMismatchNmax 2 --alignEndsType Local \
    --outSAMattributes NH HI AS nM MD --outSAMtype BAM SortedByCoordinate --limitBAMsortRAM 8000000000 \
    --quantMode TranscriptomeSAM GeneCounts --outTmpDir $B/tmp/star_local_$run > $L.star 2>&1 || { st "FAILED local STAR $run"; continue; }
  rm -f $d/clean.fq
  samtools index $d/Aligned.sortedByCoord.out.bam
  samtools sort -@ $T -m 1G -o $d/tx.final.bam $d/Aligned.toTranscriptome.out.bam && rm $d/Aligned.toTranscriptome.out.bam
  samtools index $d/tx.final.bam; ln -sf Aligned.sortedByCoord.out.bam $d/genome.final.bam; samtools index $d/genome.final.bam
  touch $d/done; st "local realign ok mm1s $run: $(grep -m1 'Uniquely mapped reads number' $d/Log.final.out | cut -f2) unique"
done
bash $B/e8_stage3_v2.sh mm1s_local
