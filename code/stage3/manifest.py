"""python manifest.py OUT_DIR   (run in ~/touchcheck; replay output lines are in logs/replay_*.log)"""
import csv, glob, json, sys, analyse3 as A
from pathlib import Path
_, C, W = A.run("runs/correct_R", "runs/swap_R", json.load(open("runs/vision_R.json")))
E = {tuple(Path(e["path"]).with_suffix("").parts[-2:]): e for e in C + W}
K = {"correct_R_430": "correct pick", "correct_R_730": "correct pick", "swap_R_69": "natural wrong pick", "swap_R_75": "natural wrong pick", "swap_R_136": "wrong pick caught by the weight check (full original episode)",
     "swap_R_136_stopped": "wrong pick caught by the weight check (stopped after the check)", "swap_R_72_stopped": "wrong pick caught by the weight check (stopped after the check)", "swap_R_152": "wrong pick that was missed"}
rep = {}
for f in glob.glob("logs/replay_*.log"):
    for l in open(f):
        if l.startswith('{"clip"'): r = json.loads(l); rep[r["clip"]] = r
with open(f"{sys.argv[1]}/manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["clip", "category", "group", "episode", "instruction given to the model", "object the user wants", "object lifted", "lift time (sim s)", "measured load N (no noise)", "measured weight g", "expected weight g (nominal)", "gripper width mm", "alarm probability (width + weight, better sensors)", "verdict", "replay matches record", "max height difference mm", "note"])
    for k, c in K.items():
        d, i = k.replace("_stopped", "").rsplit("_", 1); e = E[d, i]; p = e.get("p", {}).get("good+load"); r = rep.get(k); s = k.endswith("_stopped")
        from masses import R
        w.writerow([k, c, d, i, e["instr"], e["target"], e["lifted"], round((e["t_lift"] + 1) / 20, 2), round(e["load"], 2), round(e["load"] / 9.81 * 1000), R[e["target"]][0], round(e["width"], 1), "" if p is None else round(p, 3),
                    "" if p is None else "alarm" if p > .5 else "pass", r and r["matches_record"], r and r["max_height_diff_mm"], "replays the original record up to the stop; the 3 s after it are added simulation, the robot did not stop in the original experiment" if s else ""])
        print(k, e["instr"], e["lifted"], "success", e["success"], round(e["load"], 2), p, r and r["matches_record"])
