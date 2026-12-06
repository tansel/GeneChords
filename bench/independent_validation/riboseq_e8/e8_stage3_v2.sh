#!/usr/bin/env bash
# E8 stage 3 on gpucampus1 (PREREG amendment 4): RiboCode per cohort.
# prepare_transcripts once on GENCODE v45; metaplots on every library's deduplicated
# transcriptome BAM (P-site offsets for read lengths whose frame-0 share is at least
# 0.65 with frame 0 > frame 1 and frame 2 at p < 0.001); RiboCode on the pooled
# libraries of the cohort, ATG starts, at least 10 codons, BH-adjusted p < 0.05.
# Usage: bash e8_stage3.sh mm1s sw480 [cd8_ribo]. Runs at nice 10 beside stage 2.
set -uo pipefail
B=/media/tansel/SSDExtea/riboseq
export PATH=~/miniconda3/envs/riboseq/bin:$PATH
A=$B/ref/ribocode_annot_v45; O=$B/ribocode
mkdir -p $O $B/logs/stage3
st() { echo "$(date '+%F %T') $*" | tee -a $B/status3.txt; }

if [ ! -f $A/transcripts_cds.txt ]; then
  st "annot: prepare_transcripts start"
  prepare_transcripts -g $B/ref/genes.gtf -f $B/ref/genome.fa -o $A > $B/logs/stage3/prepare.log 2>&1 \
    && st "annot: ok" || { st "annot: FAILED"; exit 1; }
fi

for c in "$@"; do
  # read lengths given to metaplots, from the amendment 4a windows
  case $c in mm1s|mm1s_local) m=25; M=36;; sw480) m=24; M=36;; cd8_ribo) m=26; M=42;; esac
  d=$O/$c; mkdir -p $d
  ls $B/aligned/$c/*/done | sed 's#/done#/tx.final.bam#' > $d/bams.txt
  n=$(wc -l < $d/bams.txt)
  for bam in $(cat $d/bams.txt); do
    run=$(basename $(dirname $bam))
    [ -f $d/$run/metaplots_pre_config.txt ] && continue
    mkdir -p $d/$run
    (cd $d/$run && metaplots -a $A -r $bam -s yes -m $m -M $M -o metaplots > $B/logs/stage3/$run.metaplots 2>&1) \
      && st "metaplots ok $c $run: $(grep -v '^#' $d/$run/metaplots_pre_config.txt | grep -c .) config lines" \
      || st "metaplots FAILED $c $run"
  done
  # pooled config: one block per library, as RiboCode expects
  { echo -e "# SampleName\tAlignmentFile\tStranded(yes/reverse)\tP-siteReadLength\tP-siteLocations"
    for bam in $(cat $d/bams.txt); do
      run=$(basename $(dirname $bam)); grep -v '^#' $d/$run/metaplots_pre_config.txt | grep . | awk -v r=$run 'BEGIN{OFS="\t"} {$1=r; print}'
    done; } > $d/config.txt
  st "config $c: $n libraries, $(grep -vc '^#' $d/config.txt) used"
  (cd $d && RiboCode -a $A -c config.txt -l no -m 10 -g -b -o ribocode_$c > $B/logs/stage3/ribocode_$c.log 2>&1) \
    && st "RiboCode ok $c: $(($(wc -l < $d/ribocode_$c.txt)-1)) ORFs" || st "RiboCode FAILED $c"
done
