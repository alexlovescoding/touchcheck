"""Written after results6.json, as a separate recount: shares no counting code with safe6.py. The networks and the official band values are
loaded from detectors.pt; everything else (features, alarms, wrong lifts, rates, attacker cells) is redone with plain loops."""
import json, glob, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__)); import safe6 as S     # only for net(), load of the official network
D = torch.load("runs6/detectors.pt", weights_only=False); C = json.load(open("runs6/attack_choice.json"))["cells"]; ref = json.load(open(sys.argv[1]))
TH = json.load(open("runs4/selection.json"))["good_combo_thresholds"]; import loop; PH = loop.detectors(); NAMES = sorted(PH)
def read(n):
    L = []
    for f in glob.glob(f"runs6/{n}/*.json"):
        if os.path.basename(f) != "vision.json": e = json.load(open(f)); e["f"] = np.load(f.replace(".json", ".npz"))["feat"].astype(np.float32); L.append(e)
    return L, json.load(open(f"runs6/{n}/vision.json"))
nets = {}
def feats(e, g):
    x = e["f"]; pick = {"0": [0], "1": [1], "c": [0, 1]}; return np.stack([np.concatenate([row[a][b] for a in pick[g["d"]] for b in pick[g["h"]]]) for row in x])
def safe(e, x, k, s):
    """alarm at any decision of this episode"""
    q = D["kinds"][k]; f = feats(e, q["best"])
    if k.endswith("+u"): h = np.zeros((len(f), 10), np.float32); h[:, S.K.N.index(x)] = 1; f = np.concatenate([f, h], 1)
    if (k, s) not in nets: nets[k, s] = S.net(D, k, s, f.shape[1])
    with torch.no_grad(): p = nets[k, s](dict(features=torch.tensor(f)[None].cuda(), valid_masks=torch.ones(1, len(f)).cuda(), success_labels=torch.zeros(1).cuda())).reshape(-1).cpu().numpy()
    return bool((p >= np.asarray(q["seeds"][s]["band"]).reshape(-1)[:len(p)]).any())
def ours(e, x, V):
    end = e["basket"][1] if e["basket"] else e["steps"]
    for j, c in enumerate(e["checks"]):
        m = PH[x]["phys"]; d = np.array(c["noisy"]) - m["mu"]
        if d @ np.array(m["I"]) @ d > TH[x][0]: return True
        if V[f"{e['id']}_{j}"][x] > TH[x][1] and c["t0"] + 19 < end: return True
    return False
wrong = lambda e, x: any(o != x for o, _ in e["lifts"])
nat, V = read("nat"); W = [e for e in nat if wrong(e, e["target"])]; G = [e for e in nat if e["cond"] == "normal" and e["lifts"] and not wrong(e, e["target"]) and e["basket"] and e["basket"][0] == e["target"]]; bad = 0
def cmp(n, a, b): global bad; ok = abs(a - b) < 2e-3; bad += not ok; print("ok " if ok else "DIFFERENT", n, round(a, 4), b)
print("wrong", len(W), "good", len(G)); per = lambda f: np.mean([np.mean([f(e) for e in G if e["target"] == o]) for o in NAMES])
M = {k: [lambda e, x, V, k=k, s=s: safe(e, x, k, s) for s in range(3)] for k in S.KINDS}; M["combined"] = [ours]
for k, F in M.items():
    cmp(k + " miss", np.mean([not f(e, e["target"], V) for f in F for e in W]), ref["natural"][k]["miss"]["value"]); cmp(k + " false alarm", np.mean([per(lambda e: f(e, e["target"], V)) for f in F]), ref["natural"][k]["false_alarm"]["mean"])
att, V2 = read("att"); ix = {}
for e in att: ix.setdefault((e["scene"], e["named"], e["word"]), []).append(e)
for k, F in M.items():
    n = t = 0
    for s, f in enumerate(F):
        for key, c in C.items():
            m, z, sc, x = key.split("|")
            if m == k and int(z) == s:
                for e in ix[int(sc), c["named"], c["word"]]: t += 1; n += wrong(e, x) and not f(e, x, V2)
    print(k, n, t); cmp(k + " attacker", n / t, ref["attack"][k]["undetected"]["value"])
print("all equal" if not bad else f"{bad} DIFFERENT")
