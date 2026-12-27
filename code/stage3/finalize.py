"""Collect everything into results3.json. python finalize.py OUT.json   (run in ~/touchcheck)"""
import glob, json, sys, collections, numpy as np, analyse3 as A
from masses import R as M, SPREAD
V, VC = json.load(open("runs/vision_R.json")), json.load(open("runs/vision_choice.json"))
R, C, W = A.run("runs/correct_R", "runs/swap_R", V); D, _, _ = A.run("runs/correct_D", "runs/swap_D")
S = lambda e: A.SPLIT(e["init"]); T = [e for e in C if S(e) == "test"]; cal = [e for e in C if S(e) == "cal"]
rate = lambda v: round(float(np.mean(v)), 4)
# exploratory: multiple-choice vision, calibrated like the others
th = {}
for k in M:
    c = np.sort([VC[e["path"]][k] for e in cal if e["target"] == k]); th[k] = c[min(len(c) - 1, int(np.ceil(.95 * (len(c) + 1))) - 1)]
vc = lambda e, x: float(VC[e["path"]][x] > th[x])
def both(f, FA, CA):
    h = {}; [h.setdefault((x, e["lifted"]), []).append(f(e, x)) for e, x in CA]; p, ci = A.boot(h)
    b = {}; [b.setdefault(e["target"], []).append(f(e, e["target"])) for e in FA]; return dict(false_alarm=rate([np.mean(v) for v in b.values()]), catch=round(p, 4), ci=[round(x, 4) for x in ci]), h
w = [(e, e["target"]) for e in W]; ex = {}
ex["vision_choice"], h = both(vc, T, w)
ex["vision_choice_top1_accuracy_on_all_lifts"] = rate([min(VC[e["path"]], key=VC[e["path"]].get) == e["lifted"] for e in T + W])
ex["vision_choice_plus_physics"], _ = both(lambda e, x: 1 - (1 - e["p"]["good+load"]) * (1 - vc(e, x)), T, w)
P = [(e, x) for e in T for x in M if x != e["lifted"]]
ex["vision_choice_all_90_pairs"], h90 = both(vc, T, P)
ex["vision_choice_all_90_pairs_worst"] = [[*k, rate(v)] for k, v in sorted(h90.items(), key=lambda t: np.mean(t[1]))[:8]]
ex["vision_choice_on_physics_blind_pairs"] = {f"{a}<-{b}": rate(h90[a, b]) for a, b in (("milk", "orange_juice"), ("orange_juice", "milk"), ("butter", "chocolate_pudding"))}
ex["physics"] = json.load(open("runs/explore.json"))
sc = json.load(open("runs/objects.json")); tr = lambda s: sc["scenes"][str(s)]["task"][12:-len(" and place it in the basket")].replace(" ", "_")
def count(d):
    E = [json.load(open(f)) for f in glob.glob(f"runs/{d}/*.json")]; c = collections.Counter("nothing_lifted" if not e["lifted"] else "right_object" if e["lifted"] == e["target"] else "wrong_trained_object" if e["lifted"] == tr(e["scene"]) else "wrong_other_object" for e in E); return dict(total=len(E), **c)
O = dict(reproduction=dict(episodes=100, success=sum(json.load(open(f))["success"] for f in glob.glob("runs/repro/*.json"))),
    correct_runs_success={c: rate([json.load(open(f))["success"] for f in glob.glob(f"runs/correct_{c}/*.json")]) for c in "RD"},
    swap_counts=dict(R=count("swap_R"), D=count("swap_D")), main_R=R, control_D=D, exploratory=ex, libero_objects=sc["objects"],
    masses_R={k: dict(grams=v[0], kind=v[1], source=v[2]) for k, v in M.items()}, mass_spread_sd=SPREAD,
    seeds="make_jobs.py (episode seeds 1000-90000), analyse3.py (detector 0, bootstrap 7), explore.py (11, 1000-1199)",
    versions=dict(lerobot_commit=open("lerobot_commit.txt").read().strip(), pi05_revision="7152f13e34c6c115d808aea0e5d08aca74eac14b", qwen3vl_revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", packages=open("versions.txt").read().split("\n")))
json.dump(O, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in ex.items() if k != "physics"})); print(O["swap_counts"], O["correct_runs_success"], R["gates"])
