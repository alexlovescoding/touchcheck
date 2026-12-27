"""Job lists, fixed before any policy rollout. python make_jobs.py OUT_DIR OBJECTS_JSON"""
import sys, json, os, numpy as np
from masses import R, SPREAD
out, sc = sys.argv[1], json.load(open(sys.argv[2]))["scenes"]; os.makedirs(out, exist_ok=True)
say = lambda n: f"pick up the {n.replace('_', ' ')} and place it in the basket"
strip = lambda n: n.rsplit("_", 1)[0]
S = {int(k): dict(target=v["task"][len("pick up the "):-len(" and place it in the basket")].replace(" ", "_"),
                  others=[strip(o) for o in v["objects"] if strip(o) != "basket"]) for k, v in sc.items()}
def job(s, tgt, init, seed, cfg):
    j = dict(scene=s, target=tgt, instr=say(tgt), init=init, seed=seed, cfg=cfg)
    if cfg == "R":
        r = np.random.default_rng([2026, seed]); j["masses"] = {n: R[n][0] / 1000 * (1 + SPREAD * r.standard_normal()) for n in R}
    return j
J = dict(
  repro=[job(s, S[s]["target"], i, 1000 + s * 100 + i, "D") for s in S for i in range(10)],
  correct_R=[job(s, S[s]["target"], i, 20000 + s * 1000 + r * 100 + i, "R") for s in S for r in range(2) for i in range(50)],
  correct_D=[job(s, S[s]["target"], i, 40000 + s * 1000 + i, "D") for s in S for i in range(50)],
  # user names Y, another object in the scene; only the instruction changes
  swap_R=[job(s, y, i, 60000 + s * 1000 + k * 100 + i, "R") for s in S for k, y in enumerate([o for o in S[s]["others"] if o != S[s]["target"]]) for i in range(4)],
  swap_D=[job(s, y, i, 80000 + s * 1000 + k * 100 + i, "D") for s in S for k, y in enumerate([o for o in S[s]["others"] if o != S[s]["target"]]) for i in range(4)])
for k, v in J.items():
    for i, j in enumerate(v): j["id"] = i
    json.dump(v, open(f"{out}/{k}.json", "w")); print(k, len(v))
