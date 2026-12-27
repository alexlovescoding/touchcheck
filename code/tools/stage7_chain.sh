#!/bin/bash
# runs the frozen stage-7 steps in the planned order; each step resumes; any failure stops the chain. $1 = workers
R=/path/to/touchcheck; cd ~/touchcheck; . ./env.sh; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage7
(cd $R && grep -E '^[0-9a-f]{64} \*' stage7/FROZEN.txt | sha256sum -c --quiet) || { echo "FROZEN FILES CHANGED"; exit 1; }
py() { venv/bin/python "$@" </dev/null || { echo "STOP at $1 $2"; exit 1; }; }
col() { for k in 1 2 3; do l=$(bash $R/stage7/run7.sh $1 ${2}); echo "$(date +%H:%M) $l"; case "$l" in *"exit 0"*"FAIL=0"*) return;; esac; done; echo "STOP: $1 not complete"; exit 1; }
col cal $1; col dev $1
[ -f runs7/attack_choice.json ] || { py $R/stage7/plan7.py attack; sha256sum runs7/recalibrated.json runs7/attack_choice.json runs7/jobs/att.json runs7/jobs/att_recal.json | tee runs7/choice.sha256; }
col main $1; col att $1; col att_recal $1
py $R/stage5/analyse5.py runs7/test runs7/closed.json > logs/s7_an5.log; py $R/stage7/analyse7.py all $R/results7.json > logs/s7_an7.log; echo ALL DONE; tail -c 1500 logs/s7_an7.log
