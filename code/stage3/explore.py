"""EXPLORATORY checks, added after the main result was seen. They do not touch the gates.
Load is mass*g plus the measured per-grasp error, so other product weights can be tried without new rollouts
(assumes grip width does not change with weight; checked below by comparing configurations R and D)."""
import copy, json, sys, numpy as np, analyse3 as A
from masses import R as M, SPREAD
C0 = [e for e in A.load("runs/correct_R") if e["t_lift"] is not None and e["lifted"] == e["target"]]
W0 = [e for e in A.load("runs/swap_R") if e["t_lift"] is not None and e["lifted"] != e["target"]]
D0 = [e for e in A.load("runs/correct_D") if e["t_lift"] is not None and e["lifted"] == e["target"]]
def score(C, W, tier="good"):
    r = {}
    for ul in (False, True):
        fa, hit = A.detect(C, W, tier, ul); p, ci = A.boot(hit)
        r["W+load" if ul else "W"] = dict(false_alarm=round(float(np.mean(list(fa.values()))), 4), catch=round(p, 4), ci=[round(x, 4) for x in ci], pairs_equal=round(float(np.mean([np.mean(v) for v in hit.values()])), 4))
    return r, hit
def reweigh(E, f, rng):
    o = []
    for e in E:
        e = {k: v for k, v in e.items() if k != "p"}; e["load"] = f(e["lifted"], e, rng) * A.G + e["load_err"]; o.append(e)
    return o
out = {}
out["width_shift_R_minus_D_mm"] = {k: round(float(np.mean([e["width"] for e in C0 if e["target"] == k]) - np.mean([e["width"] for e in D0 if e["target"] == k])), 2) for k in M}
# 1. every ordered pair equally common: held-out correct grasps of Y presented as if the user had asked for X
T = [e for e in C0 if A.SPLIT(e["init"]) == "test"]
allp = [dict({k: v for k, v in e.items() if k != "p"}, target=x) for x in M for e in T if e["lifted"] != x]
for tier in A.NOISE:
    r, hit = score(C0, allp, tier); out[f"all_90_pairs_{tier}"] = r; out[f"all_90_pairs_{tier}_worst"] = [[*k, round(float(np.mean(v)), 3)] for k, v in sorted(hit.items(), key=lambda t: np.mean(t[1]))[:8]]
# 2. containers with unknown contents left (30-100%), in training and test alike
OPEN = {"ketchup", "bbq_sauce", "salad_dressing", "milk", "orange_juice"}
part = lambda k, e, r: e["true_mass"][k] * (r.uniform(.3, 1) if k in OPEN else 1)
rng = np.random.default_rng(11); out["part_used_containers"], _ = score(reweigh(C0, part, rng), reweigh(W0, part, rng))
# 3. my package/size assumptions wrong: every product's weight off by a random factor of up to 1.5x, 200 draws
g = []
for s in range(200):
    rng = np.random.default_rng(1000 + s); f = {k: np.exp(rng.uniform(-np.log(1.5), np.log(1.5))) for k in M}; w = lambda k, e, r: e["true_mass"][k] * f[k]
    r, _ = score(reweigh(C0, w, rng), reweigh(W0, w, rng)); g.append((r["W+load"]["catch"], r["W+load"]["false_alarm"], r["W+load"]["catch"] - r["W"]["catch"]))
g = np.array(g); out["random_weights_x1.5"] = dict(catch_median=float(np.median(g[:, 0])), catch_min=float(g[:, 0].min()), catch_p5=float(np.percentile(g[:, 0], 5)), fa_max=float(g[:, 1].max()), gain_median=float(np.median(g[:, 2])), gain_min=float(g[:, 2].min()), share_meeting_C2_and_15pt=float(np.mean((g[:, 0] >= .7) & (g[:, 1] <= .05) & (g[:, 2] >= .15))))
json.dump(out, open(sys.argv[1], "w"), indent=1); print(json.dumps(out, indent=None))
