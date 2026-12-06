#!/bin/bash
# Waits for the cc2 queue, then runs the well-position control. Start under tmux:
#   ssh gpucampus1 'tmux new-session -d -s cc3 "bash /media/tansel/PHEAVEN2/GeneChords/cc3_after_cc2.sh"'
cd /media/tansel/PHEAVEN2/GeneChords || exit 1
PY=~/miniconda3/envs/tahoe/bin/python
ST=/media/tansel/PHEAVEN2/GeneChords/QUEUE_STATUS.txt
until grep -q "cc2 queue finished" "$ST"; do sleep 120; done
echo "$(date -Is) START position-control" >> "$ST"
if $PY -u tahoe_position_control.py >> cc3_position_control.log 2>&1; then echo "$(date -Is) OK    position-control" >> "$ST"
else echo "$(date -Is) FAIL  position-control (see cc3_position_control.log)" >> "$ST"; fi
echo "$(date -Is) cc3 finished" >> "$ST"
