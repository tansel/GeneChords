#!/usr/bin/env bash
# E8 stage 1 on gpucampus1: conda env, raw data, references, STAR index.
# Data on SSDExtea. Each run: .sra from NCBI's AWS mirror (about 40 MB/s with 6 in
# parallel, against 0.3 MB/s from EBI), vdb-validate, fasterq-dump, pigz, delete .sra.
# Progress in status.txt. Safe to rerun: finished steps are skipped.
set -uo pipefail
B=/media/tansel/SSDExtea/riboseq
CONDA=~/miniconda3/bin/conda
ENV=~/miniconda3/envs/riboseq
mkdir -p $B/{sra,fastq,ref,logs,tmp}
st() { echo "$(date '+%F %T') $*" | tee -a $B/status.txt; }

# 1. env
if [ ! -x $ENV/bin/STAR ]; then
  st "env: creating riboseq"
  $CONDA create -y -n riboseq --override-channels -c conda-forge -c bioconda \
    python=3.10 sra-tools cutadapt umi_tools bowtie2 star samtools salmon subread \
    ribocode ribotricer seqkit bedtools pigz gffread > $B/logs/env.log 2>&1 \
    && st "env: ok" || { st "env: FAILED, see logs/env.log"; exit 1; }
fi
export PATH=$ENV/bin:$PATH

# 2. references, in the background (EBI is slow from campus)
(
  cd $B/ref
  E=https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_45
  for f in GRCh38.primary_assembly.genome.fa.gz gencode.v45.primary_assembly.annotation.gtf.gz \
           gencode.v45.transcripts.fa.gz MD5SUMS; do
    wget -q -c $E/$f || st "ref: FAILED $f"
  done
  for f in GRCh38.primary_assembly.genome.fa.gz gencode.v45.primary_assembly.annotation.gtf.gz gencode.v45.transcripts.fa.gz; do
    grep " $f\$" MD5SUMS | md5sum -c --quiet && st "ref: md5 ok $f" || st "ref: MD5 BAD $f"
  done
  wget -q -c http://gtrnadb.ucsc.edu/genomes/eukaryota/Hsapi38/hg38-mature-tRNAs.fa || st "ref: FAILED tRNA"
  wget -q -O rDNA_45S_NR_046235.fa "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NR_046235.3&rettype=fasta" || st "ref: FAILED 45S"
  st "ref: downloads done"
  if [ ! -f star_v45_sparse2/SA ]; then
    zcat GRCh38.primary_assembly.genome.fa.gz > genome.fa && zcat gencode.v45.primary_assembly.annotation.gtf.gz > genes.gtf
    mkdir -p star_v45_sparse2
    st "ref: STAR index start"
    STAR --runMode genomeGenerate --runThreadN 6 --genomeDir star_v45_sparse2 --genomeFastaFiles genome.fa \
      --sjdbGTFfile genes.gtf --sjdbOverhang 100 --genomeSAsparseD 2 --limitGenomeGenerateRAM 30000000000 \
      --outTmpDir $B/tmp/star_idx > $B/logs/star_index.log 2>&1 && st "ref: STAR index ok" || st "ref: STAR index FAILED"
  fi
) &
REFPID=$!

# 3. raw data
one() {
  set -uo pipefail
  proj=$1 run=$2
  out=$B/fastq/$proj
  mkdir -p $out
  if ls $out/${run}*.fastq.gz >/dev/null 2>&1 && [ -f $out/$run.done ]; then return 0; fi
  curl -s -f -C - --retry 5 -o $B/sra/$run https://sra-pub-run-odp.s3.amazonaws.com/sra/$run/$run || { st "data: download FAILED $run"; return 1; }
  vdb-validate $B/sra/$run > $B/logs/$run.validate 2>&1 || { st "data: VALIDATE FAILED $run"; return 1; }
  fasterq-dump --split-files --threads 2 --temp $B/tmp -O $out $B/sra/$run > $B/logs/$run.dump 2>&1 || { st "data: dump FAILED $run"; return 1; }
  pigz -p 2 $out/${run}*.fastq && rm -f $B/sra/$run && touch $out/$run.done && st "data: ok $proj $run"
}
export -f one st; export B
tail -n +2 runs.tsv | cut -f1,2 | xargs -P 6 -n 2 bash -c 'one "$0" "$1"'
st "data: all runs attempted, $(ls $B/fastq/*/*.done | wc -l) of $(($(wc -l < runs.tsv)-1)) done"
wait $REFPID
st "stage 1 finished"
