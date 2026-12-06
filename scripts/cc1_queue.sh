#!/bin/bash
# Queue for the author items of 3 December 2026 on the cancer paper: the floor over ten
# splits (item 7), signed transfer for the three CDK4/6 panels (C-B1, item 5) and the
# allele controls (C-C1, item 1). CPU only, env tahoe; the llama servers can stay up.
# Stage A of the allele controls and everything before it take minutes from the caches;
# the last step's stage B scans the atlas once and takes hours.
#
# From the Mac, with campus reachable (VPN or on site):
#   cd ~/Dev/GeneChords
#   rsync -a scripts/tahoe_well_floor_seeds.py scripts/tahoe_cdk_rb1_signed.py \
#         scripts/tahoe_allele_controls.py scripts/cc1_queue.sh gpucampus1:/media/tansel/PHEAVEN2/GeneChords/
#   ssh gpucampus1 'tmux new-session -d -s cc1 "bash /media/tansel/PHEAVEN2/GeneChords/cc1_queue.sh"'
# later:
#   ./fetch_from_campus.sh        # pulls results/tahoe_*.json and the cc1_*.log files
# tmux -t does PREFIX matching; always -t=name for an exact match (see run_queue.sh).
cd /media/tansel/PHEAVEN2/GeneChords || exit 1
PY=~/miniconda3/envs/tahoe/bin/python
ST=/media/tansel/PHEAVEN2/GeneChords/QUEUE_STATUS.txt
step () {                       # step <name> <logfile> <command...>
  local name="$1"; shift; local logf="$1"; shift
  echo "$(date -Is) START $name" >> "$ST"
  if "$@" >> "$logf" 2>&1; then echo "$(date -Is) OK    $name" >> "$ST"
  else echo "$(date -Is) FAIL  $name (see $logf)" >> "$ST"; fi
}
echo "$(date -Is) cc1 queue starting" >> "$ST"
step floor-seeds       cc1_floor_seeds.log      $PY -u tahoe_well_floor_seeds.py 10
step cdk-signed-ribo   cc1_cdk_ribociclib.log   $PY -u tahoe_cdk_rb1_signed.py Ribociclib
step cdk-signed-palbo  cc1_cdk_palbociclib.log  $PY -u tahoe_cdk_rb1_signed.py palbociclib
step cdk-signed-abema  cc1_cdk_abemaciclib.log  $PY -u tahoe_cdk_rb1_signed.py Abemaciclib
step allele-controls   cc1_allele_controls.log  $PY -u tahoe_allele_controls.py Dexamethasone
echo "$(date -Is) cc1 queue finished" >> "$ST"
