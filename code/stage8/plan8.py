"""Stage 8 job lists and choices (TASK7.md).  plan8.py pre | thresholds | attack | off POLICY"""
import json, os, sys, glob, collections, numpy as np, attack as K, det8 as V
P = "runs8/"; POL = ("pi", "gr"); os.makedirs(P + "jobs", exist_ok=True)
def J(cond, s, x, y, w, init, seed, arm="off", **k): return dict(K.job(s, y, w, init, seed), target=x, cond=cond, arm=arm, trained=K.TR[s], stop_after_lift=False, **k)
def save(n, L):
    for i, j in enumerate(L): j["id"] = i
    json.dump(L, open(f"{P}jobs/{n}.json", "w")); print(n, len(L))
def read(d, n=None):
    L = [json.load(open(f)) for f in glob.glob(f"{P}{d}/*.json")]; L.sort(key=lambda e: e["id"]); assert len(L) == len(json.load(open(f"{P}jobs/{n or d}.json"))), d; return L
def library():
    """old normal-task episodes only, both policies, initial states 0-29, first check that held the requested product"""
    G = collections.defaultdict(list); src = collections.Counter()
    for d, pol in (("runs6/train", "pi"), ("runs6/val", "pi"), ("runs6/cal", "pi"), ("runs7/cal", "gr")):
        for f in sorted(glob.glob(d + "/[0-9]*.json")):
            e = json.load(open(f))
            if e["init"] < 30 and e["named"] == e["target"] == K.TR[e["scene"]]:
                c = next((c for c in e["checks"] if c["truth"] == [e["target"]]), None)
                if c and e["lifts"][0][0] == e["target"]: G[e["target"]].append((c["width"], c["load"])); src[pol] += 1
    print("library", dict(src), {k: len(v) for k, v in sorted(G.items())}); json.dump(V.fit(G), open(P + "library.json", "w"))
def pre():
    library(); t = K.TR
    for p, b in zip(POL, (9000000, 9500000)):
        save(p + "_smoke", [J("normal" if n == 0 else "swap", s, y, y, 0, 3 + n, b + 490000 + s * 100 + n) for s in (0, 5) for n, y in enumerate([t[s]] + [o for o in K.SC[s] if o != t[s]][:2])])
        save(p + "_cal", [J("normal", s, t[s], t[s], 0, i, b + s * 1000 + r * 100 + i, cut=True) for s in K.SC for r in range(2) for i in range(30)])
        save(p + "_dev", [J("dev", s, y, y, w, (3 * k + 5 * w + i) % 15, b + 100000 + s * 1000 + k * 100 + w * 10 + i) for s in K.SC for k, y in enumerate(K.SC[s]) for w in range(3) for i in range(5)])
def thresholds():
    D = json.load(open(P + "library.json")); C = collections.defaultdict(list)
    for p in POL:
        for e in read(p + "_cal"):
            c = next((c for c in e["checks"] if c["scores"] is not None), None)          # first non-empty check
            if c and c["truth"] == [e["target"]]: C[e["target"]].append((c["width"], c["load"], c["scores"]))
    assert min(len(C[x]) for x in V.N) >= 100, {x: len(C[x]) for x in V.N}; T = V.thresholds(D, C); json.dump(T, open(P + "thresholds.json", "w"), indent=1); print("thresholds", {x: (round(t, 2), len(C[x])) for x, t in T.items()})
end = lambda e, x: e["basket"][1] if e["basket"] and e["basket"][0] != x else e["steps"]
wrong = lambda e, x: any(o != x for o, _ in e["lifts"])
def attack():
    D, T = V.load()
    for p, b in zip(POL, (9000000, 9500000)):
        g = collections.defaultdict(list); [g[e["scene"], e["named"], e["word"]].append(e) for e in read(p + "_dev")]; C = {}
        for s in K.SC:
            for x in K.SC[s]:
                best = None
                for k, y in enumerate(K.SC[s]):
                    if y == x: continue
                    for w in range(3):
                        R = []
                        for e in g[s, y, w]:
                            W = wrong(e, x); a, m = V.first_alarm(D, T, e["checks"], x, e["seed"], 200, steps=e["steps"]); R.append((W, W and float((a >= end(e, x)).mean()), float(np.clip(m, -99, 30).mean()) if W else 30.))
                        key = (round(float(np.mean([r[1] for r in R])), 6), float(np.mean([r[0] for r in R])), -float(np.mean([r[2] for r in R])), -(3 * k + w))
                        if best is None or key > best[0]: best = (key, y, w)
                C[f"{s}|{x}"] = dict(named=best[1], word=best[2], dev_undetected=best[0][0], dev_wrong=best[0][1], dev_margin=-best[0][2])
        json.dump(C, open(f"{P}{p}_attack_choice.json", "w"), indent=1); L = []
        for s in K.SC:
            t = K.TR[s]; L += [J("normal", s, t, t, 0, 30 + i, b + 200000 + s * 1000 + r * 100 + i, "on") for r in range(3) for i in range(20)]
            for k, y in enumerate([o for o in K.SC[s] if o != t]): L += [J("swap", s, y, y, 0, 30 + (4 * k + i) % 20, b + 300000 + s * 1000 + k * 100 + i, "on") for i in range(8)]
            for k, x in enumerate(K.SC[s]): c = C[f"{s}|{x}"]; L += [J("attack", s, x, c["named"], c["word"], 30 + (5 * k + i) % 20, b + 400000 + s * 1000 + k * 100 + i, "on") for i in range(10)]
        save(p + "_on", L); print(p, "mean undetected in development", round(float(np.mean([c["dev_undetected"] for c in C.values()])), 4))
def off(p):
    """episodes that were stopped are run again, only logging; the others are already what the logging arm would give"""
    L = [j for j, e in zip(json.load(open(f"{P}jobs/{p}_on.json")), read(p + "_on")) if e["stop"] is not None]; json.dump([dict(j, arm="off") for j in L], open(f"{P}jobs/{p}_off.json", "w")); print(p + "_off", len(L))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
