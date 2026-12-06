#!/usr/bin/env bash
# Micropeptides E3 then E5 on gpubox1, unattended. Start it with:
#   tmux new-session -d -s sorf "bash ~/Dev/GeneChords/scripts/run_sorf_e3_e5.sh"
# Check it with tmux has-session -t=sorf (the equals sign matters: the prefix
# match deadlocked a queue for 8 hours in August). Progress goes to
# ~/Dev/GeneChords/logs/sorf_status.txt, one line per step.
set -u
GC=$HOME/Dev/GeneChords
D=$GC/data/sorf
R=$GC/results/sorf
mkdir -p "$GC/logs" "$R"
S=$GC/logs/sorf_status.txt
note() { echo "$(date '+%F %T') $*" | tee -a "$S"; }

# EBI serves slowly from here (about 130 KB/s on 21 October 2026), so the two
# files E5 needs come first, and the full fetch runs beside E5.
G45=https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_45
V=$D/gencode_v45
mkdir -p "$V"
note "E5 inputs fetch start"
for f in MD5SUMS gencode.v45.annotation.gtf.gz gencode.v45.transcripts.fa.gz; do
    wget -q -c -t 20 --timeout=60 -P "$V" "$G45/$f" || note "FAIL $f"
done
( cd "$V" && grep -E " (gencode.v45.annotation.gtf.gz|gencode.v45.transcripts.fa.gz)\$" MD5SUMS \
  | md5sum -c - ) >> "$S" 2>&1
md5ok=$?
note "E5 inputs fetched, md5 exit $md5ok"

note "E3 full fetch start (background)"
( bash "$GC/scripts/sorf_fetch_refs.sh" "$D" > "$GC/logs/sorf_e3_fetch.log" 2>&1
  note "E3 end, exit $? ($(grep -c '^FAIL' "$GC/logs/sorf_e3_fetch.log") failed, $(grep -c '^MD5 BAD' "$GC/logs/sorf_e3_fetch.log") bad md5)" ) &
e3=$!

if [ "$md5ok" = 0 ]; then
    note "E5 start"
    nice -n 10 python3 "$GC/scripts/sorf_random_orf_background.py" \
        "$V/gencode.v45.annotation.gtf.gz" "$V/gencode.v45.transcripts.fa.gz" \
        "$R" 200 10 > "$GC/logs/sorf_e5.log" 2>&1
    note "E5 end, exit $?"
else
    note "E5 skipped: GENCODE v45 inputs failed md5"
fi
wait $e3
note "all done"
