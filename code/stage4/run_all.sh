#!/bin/bash
# full stage-4 chain; every step is fixed in advance
cd ~/touchcheck; . ./env.sh; R=/path/to/touchcheck; py=venv/bin/python
roll(){ $py $R/stage3/rollout.py runs4/$1 --jobs runs4/jobs/$1.json --workers 9 > logs/s4_$1.log 2>&1 </dev/null; echo "$1 $(grep finished logs/s4_$1.log) FAIL=$(grep -c FAIL logs/s4_$1.log) $(date +%T)"; }
see(){ o=$1; shift; $py $R/stage3/vision_choice.py runs4/$o "$@" </dev/null 2>&1 | tail -1; date +%T; }
roll dev; roll cal; see vision_dev_cal.json runs4/dev runs4/cal
$py $R/stage4/attack.py select || exit 1
sha256sum runs4/selection.json runs4/jobs/test.json runs4/jobs/fill.json
roll test; roll fill; roll fa; see vision_test.json runs4/test runs4/fill runs4/fa
$py $R/stage4/attack.py analyse $R/results4.json > logs/s4_analyse.log 2>&1; echo "analyse exit $?"; head -c 300 logs/s4_analyse.log
