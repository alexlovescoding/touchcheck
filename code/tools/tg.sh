cd ~/touchcheck; . ./env.sh; R=/path/to/touchcheck; export PYTHONPATH=$PYTHONPATH:$R/stage4:$R/stage5:$R/stage7 HF_HUB_OFFLINE=1
timeout 540 venv/bin/python $R/stage7/groot_model.py </dev/null
echo exit $?
