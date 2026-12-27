#!/bin/bash
# run8.sh JOBS WORKERS   JOBS such as pi_cal; safe to run again
R=/path/to/touchcheck; cd ~/touchcheck; . ./env.sh; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage7:$R/stage8 PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
venv/bin/python $R/stage8/loop8.py runs8/$1 --policy ${1%%_*} --jobs runs8/jobs/$1.json --workers $2 > logs/s8_$1.log 2>&1 </dev/null; echo "$1 exit $? $(tail -1 logs/s8_$1.log) FAIL=$(grep -c FAIL logs/s8_$1.log)"
