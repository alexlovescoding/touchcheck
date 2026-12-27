#!/bin/bash
# run7.sh NAME [WORKERS]   collects one job list; safe to run again after an interruption
cd ~/touchcheck; . ./env.sh; R=/path/to/touchcheck; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage7 PYTORCH_ALLOC_CONF=expandable_segments:True
d=$1; case $1 in main|att) d=test;; esac
venv/bin/python $R/stage7/loop7.py runs7/$d --jobs runs7/jobs/$1.json --workers ${2:-6} > logs/s7_$1.log 2>&1 </dev/null; echo "$1 exit $? $(tail -1 logs/s7_$1.log) FAIL=$(grep -c FAIL logs/s7_$1.log)"
