#!/bin/bash
# official grid in 4 shards, then selection, final seeds and bands
cd ~/touchcheck; . ./env.sh; R=/path/to/touchcheck; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage6 WANDB_MODE=disabled
for i in 0 1 2 3; do venv/bin/python $R/stage6/safe6.py grid $i 4 </dev/null > logs/s6_grid$i.log 2>&1 & done; wait
tail -qn1 logs/s6_grid?.log; venv/bin/python $R/stage6/safe6.py final </dev/null 2>&1 | tail -14 && venv/bin/python $R/stage6/safe6.py choose </dev/null 2>&1 | tail -3 && venv/bin/python $R/stage6/plan6.py attack </dev/null
