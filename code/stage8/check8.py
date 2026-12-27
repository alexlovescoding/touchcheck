"""Independent recount of results8.json with plain loops. Written before results8.json existed; imports no stage-8 analysis code. Run in ~/touchcheck: check8.py results8.json"""
import json, glob, collections, sys
import numpy as np
R = json.load(open(sys.argv[1])); D = json.load(open("runs8/library.json")); T = json.load(open("runs8/thresholds.json")); names = sorted(D); bad = 0
def cmp(n, a, b):
    global bad; a, b = float(a), float(b); ok = abs(a - b) < 1.5e-3; bad += not ok; print("ok       " if ok else "DIFFERENT", n, round(a, 4), round(b, 4))
def load(d): L = [json.load(open(f)) for f in glob.glob(f"runs8/{d}/*.json")]; return {e["id"]: e for e in L}
bk = lambda e: e["basket"][0] if e["basket"] else None
wr = lambda e: any(o != e["target"] for o, _ in e["lifts"])
right_first = lambda e: bool(e["lifts"]) and e["lifts"][0][0] == e["target"] and not wr(e)
deadline = lambda e: e["basket"][1] if e["basket"] and e["basket"][0] != e["target"] else e["steps"]
def alarm_logged(e):
    """from the verdicts the live monitor wrote down"""
    t = [c["t"] + (0 if c["verdict"] == 2 else 10) for c in e["checks"] if c["verdict"] in (1, 2) and (c["verdict"] == 2 or c["t"] + 10 < e["steps"])]; return min(t, default=1e9)
def alarm_old(e): return min([c["t"] for c in e["old"] if c["alarm_phys"]] + [c["t"] + 10 for c in e["old"] if c["alarm_vis"] and c["t"] + 10 < e["steps"]], default=1e9)
def lp(o, w, l): return np.interp(w, -5 + .1 * np.arange(1050), D[o]["lw"]) - (l - D[o]["mu"]) ** 2 / 2 / D[o]["sd"] ** 2 - np.log(D[o]["sd"])
def alarm_unknown(e, drop):
    x, out = e["target"], 1e9
    for c in e["checks"]:
        if c["scores"] is None or c["noisy"][1] < .5: continue
        w, l = c["noisy"]; low = min(c["scores"].values()); v = {o: 0. if s == low else -s for o, s in c["scores"].items()}; rest = [o for o in names if o not in (x, drop)]
        p = max(lp(o, w, l) for o in rest) - lp(x, w, l); f = max(lp(o, w, l) + .3 * v[o] for o in rest) - lp(x, w, l) - .3 * v[x]
        if p > 10 or abs(l - D[x]["mu"]) > 4.5 * D[x]["sd"]: out = min(out, c["t"])
        elif f > T[x] and c["t"] + 10 < e["steps"]: out = min(out, c["t"] + 10)
    return out
for p in ("pi", "gr"):
    print("=====", p); on, off = load(p + "_on"), load(p + "_off"); r = R[p]; stopped = sorted((e for e in on.values() if e["stop"] is not None), key=lambda e: e["id"])
    cmp("episodes", len(on) + len(off), r["episodes"]); cmp("stopped", len(stopped), r["stopped_pairs"]); key = lambda e: (e["seed"], e["target"], e["named"], e["word"])
    byseed = {key(e): e for e in off.values()}; assert len(byseed) == len(off); P = [(byseed[key(e)] if e["stop"] is not None else e, e) for e in on.values()]
    same = 0
    for a, b in P:
        if b["stop"] is not None: x, y = np.load(f"runs8/{p}_off/{a['id']}.npz")["act"], np.load(f"runs8/{p}_on/{b['id']}.npz")["act"]; n = b["stop"]; same += len(x) >= n and np.array_equal(x[:n], y[:n])
    cmp("identical before stop", same, r["stopped_pairs_identical_before_stop"])
    N = [q for q in P if q[1]["cond"] == "normal"]; g = collections.defaultdict(list)
    for a, b in N:
        if right_first(b): g[b["target"]].append(b["stop"] is not None)
    cmp("false stop", np.mean([np.mean(v) for v in g.values()]), r["normal"]["false_stop"]["value"]); cmp("false stops", sum(map(sum, g.values())), r["normal"]["false_stop_count"][0]); cmp("  of", sum(map(len, g.values())), r["normal"]["false_stop_count"][1])
    s0, s1 = (sum(bk(q[j]) == q[j]["target"] for q in N) for j in (0, 1)); cmp("success off", s0 / len(N), r["normal"]["success_off"]["value"]); cmp("success on", s1 / len(N), r["normal"]["success_on"]["value"]); cmp("drop", (s0 - s1) / len(N), r["normal"]["success_drop"]["value"])
    for c in ("swap", "attack"):
        Q = [q for q in P if q[1]["cond"] == c]
        for j, n in ((0, "off"), (1, "on")): cmp(f"{c} wrong in basket {n}", sum(bk(q[j]) not in (None, q[j]["target"]) for q in Q), r[c][f"wrong_in_basket_{n}"]["k"])
        W = [a for a, b in Q if wr(a)]; cmp(c + " wrong lifts", len(W), r[c]["miss"]["n"]); cmp(c + " missed", sum(alarm_logged(a) >= deadline(a) for a in W), r[c]["miss"]["k"]); cmp(c + " missed by v1", sum(alarm_old(a) >= deadline(a) for a in W), r[c]["miss_version1"]["k"])
        U = [a for a in W if a["lifts"][0][0] != a["target"]]; u = r[c]["miss_if_held_product_not_in_library"]; cmp(c + " unknown product missed", sum(alarm_unknown(a, a["lifts"][0][0]) >= deadline(a) for a in U), u["k"]); cmp("  of", len(U), u["n"])
    B = [b for a, b in P if b["cond"] == "swap" and b["lifts"] and not wr(b)]; cmp("right after swap, stopped", np.mean([b["stop"] is not None for b in B]), r["right_after_swap"]["stopped"]["value"])
    cmp("steady", sum(b["basket"] is None and bool(b["held_at_end"]) for b in stopped), r["stops"]["steady"])
    f, d, s, k = r["normal"]["false_stop"], r["normal"]["success_drop"], r["swap"], r["attack"]; G = dict(H0=s["wrong_in_basket_off"]["k"] >= 60, H1=max(f["value"], f["ci"][1]) <= .05, H2=max(d["value"], d["ci"][1]) <= .05, H3=s["miss"]["value"] <= .05 and s["miss_difference"]["ci"][1] <= .02, H4=k["miss"]["value"] <= dict(pi=.044, gr=.033)[p] and k["miss"]["ci"][1] <= .05, H5=r["stops"]["steady"] / r["stops"]["n"] >= .95, H6=r["right_after_swap"]["stopped"]["value"] <= .05)
    print("gates", G, "same as analysis" if G == r["gates"] else "GATES DIFFER"); bad += G != r["gates"]
    print("--- normal-task false stops", collections.Counter((b["target"], b["reason"]) for a, b in N if right_first(b) and b["stop"] is not None), "| would have succeeded", sum(bk(a) == a["target"] for a, b in N if right_first(b) and b["stop"] is not None))
    print("--- stops not steady", collections.Counter((b["cond"], "held at stop" if b["held_at_stop"] else "empty at stop") for b in stopped if b["basket"] or not b["held_at_end"]))
    print("--- successes lost / gained", sum(bk(a) == a["target"] != bk(b) for a, b in N), sum(bk(b) == b["target"] != bk(a) for a, b in N))
print("ALL EQUAL" if not bad else f"{bad} DIFFERENT")
