#!/bin/bash
# lerobot env and model downloads run side by side
set -e
mkdir -p ~/touchcheck/{models,logs} && cd ~/touchcheck
python3 -m venv dl && dl/bin/pip -q install uv huggingface_hub
( set -e
  [ -d lerobot ] || git clone -q --depth 1 https://github.com/huggingface/lerobot.git
  [ -d venv ] || dl/bin/uv venv -q --python /usr/bin/python3 venv
  cd lerobot
  grep -nE '^(pi|libero|transformers-dep) *=' pyproject.toml
  VIRTUAL_ENV=$HOME/touchcheck/venv ../dl/bin/uv pip install -e ".[libero,pi]" accelerate
  VIRTUAL_ENV=$HOME/touchcheck/venv ../dl/bin/uv pip freeze > ../versions.txt
  git rev-parse HEAD > ../lerobot_commit.txt
) > logs/env.log 2>&1 & A=$!
dl/bin/hf download lerobot/pi05_libero_finetuned --revision 7152f13e34c6c115d808aea0e5d08aca74eac14b --local-dir models/pi05 > logs/pi05.log 2>&1 & B=$!
dl/bin/hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir models/qwen3vl > logs/qwen.log 2>&1 & C=$!
r=0
wait $A || { echo ENV FAILED; tail -30 logs/env.log; r=1; }; echo env finished
wait $B || { echo PI05 FAILED; tail -10 logs/pi05.log; r=1; }
wait $C || { echo QWEN FAILED; tail -10 logs/qwen.log; r=1; }
tail -5 logs/env.log; cat lerobot_commit.txt; du -sh venv models/*; exit $r
