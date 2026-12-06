#!/usr/bin/env bash
# E8 stage 2 on gpucampus1 (PREREG amendment 4a): trim, move UMIs into read names,
# remove rRNA and tRNA, STAR to GRCh38 and GENCODE v45, deduplicate, salmon for RNA-seq.
# One library at a time (STAR with the sparse index needs about 17 GB of the 39 GB).
# Waits for stage 1 to finish each run. Safe to rerun: finished libraries are skipped.
set -uo pipefail
B=/media/tansel/SSDExtea/riboseq
export PATH=~/miniconda3/envs/riboseq/bin:$PATH
T=7
R=$B/ref; O=$B/aligned; Q=$B/salmon
# TEST=1 runs the first 100,000 reads of each library chemistry into test/
TEST=${TEST:-}
[ -n "$TEST" ] && { O=$B/test/aligned; }
mkdir -p $O $Q $B/logs/stage2 $B/tmp
st() { echo "$(date '+%F %T') $*" | tee -a $B/status2.txt; }

# references
if [ ! -f $R/contam.1.bt2 ]; then
  cat $R/rDNA_45S_NR_046235.fa $R/hg38-mature-tRNAs.fa > $R/contam.fa
  bowtie2-build --threads $T $R/contam.fa $R/contam > $B/logs/stage2/contam_index.log 2>&1 && st "ref: contaminant index ok"
fi
if [ ! -f $Q/index_k25/info.json ]; then
  salmon index -t $R/gencode.v45.transcripts.fa.gz -i $Q/index_k25 -k 25 --gencode -p $T \
    > $B/logs/stage2/salmon_index.log 2>&1 && st "ref: salmon index ok" || st "ref: salmon index FAILED"
fi

wait_run() { until [ -f $B/fastq/$1/$2.done ]; do sleep 120; done; }

# moves the first $1 and last $2 bases of each read into its name as _UMI
umi_to_name() {
  awk -v a=$1 -v b=$2 'NR%4==1{h=$1; next} NR%4==2{s=$0; next} NR%4==3{next}
    {n=length(s); u=substr(s,1,a) substr(s,n-b+1,b); print h"_"u; print substr(s,a+1,n-a-b); print "+"; print substr($0,a+1,n-a-b)}'
}

ribo() {
  proj=$1 run=$2 chem=$3
  d=$O/$proj/$run; [ -f $d/done ] && return 0
  wait_run $proj $run; mkdir -p $d; L=$B/logs/stage2/$run
  in=$B/fastq/$proj/$run.fastq.gz; [ -f $in ] || in=$B/fastq/$proj/${run}_1.fastq.gz
  if [ -n "$TEST" ]; then zcat $in | head -n 400000 | gzip -1 > $d/sub.fq.gz; in=$d/sub.fq.gz; fi
  case $chem in
    ottr)     cutadapt -j $T -q 20 -a AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC --discard-untrimmed -m 27 -M 52 $in 2> $L.cutadapt \
                | umi_to_name 7 0 > $d/trim.fq ;;
    nextflex) cutadapt -j $T -q 20 -a TGGAATTCTCGGGTGCCAAGG --discard-untrimmed -m 28 -M 53 $in 2> $L.cutadapt \
                | umi_to_name 4 4 > $d/trim.fq ;;
    plain)    cutadapt -j $T -q 20 -m 20 -M 45 -o $d/trim.fq $in > $L.cutadapt 2>&1 ;;
  esac
  bowtie2 -p $T -x $R/contam -U $d/trim.fq --un $d/clean.fq -S /dev/null 2> $L.bowtie2 || { st "FAILED bowtie2 $run"; return 1; }
  rm -f $d/trim.fq
  STAR --runThreadN $T --genomeDir $R/star_v45_sparse2 --readFilesIn $d/clean.fq --outFileNamePrefix $d/ \
    --outFilterMultimapNmax 1 --outFilterMismatchNmax 2 --alignEndsType Extend5pOfRead1 \
    --outSAMattributes NH HI AS nM MD --outSAMtype BAM SortedByCoordinate --limitBAMsortRAM 8000000000 \
    --quantMode TranscriptomeSAM GeneCounts --outTmpDir $B/tmp/star_$run > $L.star 2>&1 || { st "FAILED STAR $run"; return 1; }
  rm -f $d/clean.fq
  samtools index $d/Aligned.sortedByCoord.out.bam
  samtools sort -@ $T -m 1G -o $d/tx.sorted.bam $d/Aligned.toTranscriptome.out.bam && rm $d/Aligned.toTranscriptome.out.bam && samtools index $d/tx.sorted.bam
  if [ $chem = plain ]; then
    ln -sf Aligned.sortedByCoord.out.bam $d/genome.final.bam; ln -sf tx.sorted.bam $d/tx.final.bam
  else
    umi_tools dedup -I $d/Aligned.sortedByCoord.out.bam -S $d/genome.final.bam --log=$L.dedup_genome > /dev/null 2>&1 \
      && umi_tools dedup -I $d/tx.sorted.bam -S $d/tx.final.bam --log=$L.dedup_tx > /dev/null 2>&1 \
      || { st "FAILED dedup $run"; return 1; }
  fi
  samtools index $d/genome.final.bam; samtools index $d/tx.final.bam
  touch $d/done
  st "ribo ok $proj $run: $(grep -m1 'Uniquely mapped reads number' $d/Log.final.out | cut -f2) unique, $(samtools view -c $d/genome.final.bam) after dedup"
}

rna() {
  proj=$1 run=$2 chem=$3
  d=$Q/$proj/$run; [ -f $d/quant.sf ] && return 0
  wait_run $proj $run; mkdir -p $d; L=$B/logs/stage2/$run
  f=$B/fastq/$proj
  se=$f/$run.fastq.gz; [ -f $se ] || se=$f/${run}_1.fastq.gz
  case $chem in
    paired) salmon quant -i $Q/index_k25 -l A -1 $f/${run}_1.fastq.gz -2 $f/${run}_2.fastq.gz -p $T --validateMappings -o $d > $L.salmon 2>&1 ;;
    corall) cutadapt -j $T -u 12 -a AGATCGGAAGAGC -m 30 -o $d/trim.fq.gz $se > $L.cutadapt 2>&1 \
              && salmon quant -i $Q/index_k25 -l A -r $d/trim.fq.gz -p $T --validateMappings -o $d > $L.salmon 2>&1; rm -f $d/trim.fq.gz ;;
    single) salmon quant -i $Q/index_k25 -l A -r $se -p $T --validateMappings -o $d > $L.salmon 2>&1 ;;
  esac
  [ -f $d/quant.sf ] && st "rna ok $proj $run: $(grep -o '"percent_mapped": [0-9.]*' $d/aux_info/meta_info.json)" || st "FAILED salmon $run"
}

st "stage 2 start"
while IFS=$'\t' read -r -u 3 proj run strat layout title bytes; do
  case $proj in
    mm1s)     if [[ $title == *footprint* ]]; then ribo $proj $run plain; elif [ -z "$TEST" ]; then rna $proj $run single; fi ;;
    sw480)    [[ $title == *shCTRL* ]] || continue
              if [[ $title == *_RPF_* ]]; then ribo $proj $run nextflex; elif [ -z "$TEST" ]; then rna $proj $run corall; fi ;;
    cd8_rna)  [ -z "$TEST" ] && rna $proj $run paired ;;
    cd8_ribo) ribo $proj $run ottr ;;
  esac
done 3< <(tail -n +2 $B/runs.tsv | if [ -n "$TEST" ]; then grep -E '0h_MM1S_untreated_ribosome|NTC_min_RPF_1\]|Ribo-Seq, Human CD8\+ T cells, acute, donor 2'; else cat; fi)
st "stage 2 finished: $(ls $O/*/*/done | wc -l) Ribo-seq libraries, $(ls $Q/*/*/quant.sf | wc -l) RNA-seq"
