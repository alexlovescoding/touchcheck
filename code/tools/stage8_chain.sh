#!/bin/bash
# frozen stage-8 steps in the planned order; every collection resumes; any failure stops the chain. $1 = workers
R=/path/to/touchcheck; cd ~/touchcheck; . ./env.sh; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage7:$R/stage8
(cd $R && grep -E '^[0-9a-f]{64} \*' stage8/FROZEN.txt | sha256sum -c --quiet) || { echo "FROZEN FILES CHANGED"; exit 1; }
py() { venv/bin/python "$@" </dev/null || { echo "STOP at $*"; exit 1; }; }
col() { for k in 1 2 3; do l=$(bash $R/stage8/run8.sh $1 $W); echo "$(date +%H:%M) $l"; case "$l" in *"exit 0"*"FAIL=0"*) return;; esac; done; echo "STOP: $1 not complete"; exit 1; }
W=$1
[ -f runs8/thresholds.json ] || { col pi_cal; col gr_cal; py $R/stage8/plan8.py thresholds; }
[ -f runs8/gr_attack_choice.json ] || { col pi_dev; col gr_dev; py $R/stage8/plan8.py attack; sha256sum runs8/library.json runs8/thresholds.json runs8/*_attack_choice.json runs8/jobs/*_on.json | tee runs8/choice.sha256; }
sha256sum -c --quiet runs8/choice.sha256 || { echo "CHOICES CHANGED"; exit 1; }
for p in pi gr; do col ${p}_on; [ -f runs8/jobs/${p}_off.json ] || py $R/stage8/plan8.py off $p; col ${p}_off; done
py $R/stage8/analyse8.py $R/results8.json > logs/s8_an.log; echo ALL DONE; grep -A8 '"gates"' logs/s8_an.log
