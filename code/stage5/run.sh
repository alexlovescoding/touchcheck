#!/bin/bash
# run.sh NAME WORKERS
cd ~/touchcheck; . ./env.sh; R=/path/to/touchcheck; export PYTHONPATH=$PYTHONPATH:$R/stage4 PYTORCH_ALLOC_CONF=expandable_segments:True
venv/bin/python $R/stage5/loop.py runs5/$1 --jobs runs5/jobs/$1.json --workers $2 > logs/s5_$1.log 2>&1 </dev/null; tail -n 2 logs/s5_$1.log; grep -c FAIL logs/s5_$1.log
