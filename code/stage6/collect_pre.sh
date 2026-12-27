#!/bin/bash
cd ~/touchcheck; . ./env.sh; R=/path/to/touchcheck; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage6
for n in ${@:-train val cal dev nat}; do p=""; case $n in nat|att) p=--pictures;; esac
 venv/bin/python $R/stage6/collect6.py runs6/$n --jobs runs6/jobs/$n.json --workers 10 $p </dev/null > logs/s6_$n.log 2>&1; echo "$n exit $? $(tail -1 logs/s6_$n.log) FAIL=$(grep -c FAIL logs/s6_$n.log)"; done
