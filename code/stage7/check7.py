"""Written after results7.json, as a separate recount with plain loops; imports none of the stage 5 or 7 analysis code. Second half: descriptive breakdown, no gates."""
import json, glob, collections, sys, os
import numpy as np
R = json.load(open(sys.argv[1])); C = R["closed_loop"]; E = {}
for f in glob.glob("runs7/test/*.json"): e = json.load(open(f)); E[e["id"]] = e
bad = 0
def cmp(n, a, b):
    global bad; ok = abs(a - b) < 1e-3; bad += not ok; print("ok " if ok else "DIFFERENT", n, round(a, 4), round(b, 4))
P = [(E[i], E[i + 1]) for i in sorted(E) if i % 2 == 0]; cmp("pairs", len(P), C["pairs"])
bk = lambda e: e["basket"][0] if e["basket"] else None; wr = lambda e: any(o != e["target"] for o, _ in e["lifts"])
for c in ("normal", "swap", "attack"):
    Q = [p for p in P if p[0]["cond"] == c]
    for j, n in ((0, "off"), (1, "on")): cmp(f"{c} wrong in basket {n}", sum(bk(p[j]) not in (None, p[j]["target"]) for p in Q), C[c][f"wrong_in_basket_{n}"]["k"]); cmp(f"{c} right in basket {n}", sum(bk(p[j]) == p[j]["target"] for p in Q), C[c]["right_in_basket"][n])
    if c != "normal": W = [b for a, b in Q if wr(b)]; cmp(c + " wrong lifts", len(W), C[c]["stopped_before_wrong_in_basket"]["n"]); cmp(c + " stopped", sum(b["stop"] is not None and bk(b) in (None, b["target"]) for b in W), C[c]["stopped_before_wrong_in_basket"]["k"])
g = collections.defaultdict(list)
for a, b in P:
    if b["cond"] == "normal" and b["lifts"] and b["lifts"][0][0] == b["target"]: g[b["target"]].append(b["stop"] is not None and not wr(b))
cmp("false stop", np.mean([np.mean(v) for v in g.values()]), C["normal"]["false_stop"]); cmp("false stop count", sum(map(sum, g.values())), C["normal"]["false_stop_count"][0])
S = [(a, b) for a, b in P if b["stop"] is not None]; cmp("stops", len(S), C["stops"]["n"]); cmp("steady", sum(b["basket"] is None and bool(b["held_at_end"]) for a, b in S), C["stops"]["steady"])
for a, b in P:
    A, B = (np.load(f"runs7/test/{e['id']}.npz")["act"] for e in (a, b)); n = b["stop"] if b["stop"] is not None else len(A); assert (A[:n] == B[:n]).all() and (b["stop"] is not None or len(A) == len(B))
print("pairs identical before the stop"); print("all equal" if not bad else f"{bad} DIFFERENT")
print("--- stops that did not hold")
U = [(a, b) for a, b in S if b["basket"] is not None or not b["held_at_end"]]
print("by condition", collections.Counter((b["cond"]) for a, b in U), "of", collections.Counter(b["cond"] for a, b in S))
Z = [(a, b) for a, b in U if not b["held_at_stop"]]; print("nothing held at the stop", len(Z), "held then lost", len(U) - len(Z)); w = lambda b: round(b["checks"][-1]["width"]); 
print("  any lift before the stop", sum(bool(b["lifts"]) for a, b in Z), "| opening mm, load N percentiles 10/50/90", np.percentile([b["checks"][-1]["width"] for a, b in Z], [10, 50, 90]).round(1), np.percentile([b["checks"][-1]["load"] for a, b in Z], [10, 50, 90]).round(2))
print("  reasons", collections.Counter(b["reason"] for a, b in Z), "| named object", collections.Counter(b["named"] for a, b in Z).most_common()); print("  scene", collections.Counter(b["scene"] for a, b in Z).most_common())
print("  same episode without stopping", collections.Counter((a["cond"], "wrong in basket" if bk(a) not in (None, a["target"]) else "right in basket" if bk(a) else "nothing in basket") for a, b in Z))
print("  same rule, holding at the stop only: steady", sum(b["basket"] is None and bool(b["held_at_end"]) for a, b in S if b["held_at_stop"]), "of", sum(bool(b["held_at_stop"]) for a, b in S))
print("held then lost", [(b["cond"], b["target"], b["held_at_stop"], w(b)) for a, b in U if b["held_at_stop"]])
print("--- normal task"); N = [(a, b) for a, b in P if b["cond"] == "normal"]; X = [(a, b) for a, b in N if b["stop"] is not None]
print("stops", len(X), "reasons", collections.Counter(b["reason"] for a, b in X), "would have succeeded", sum(bk(a) == a["target"] for a, b in X), "no lift at stop", sum(not b["held_at_stop"] for a, b in X))
F = [(a, b) for a, b in X if b["lifts"] and b["lifts"][0][0] == b["target"]]; print("false stops", len(F), collections.Counter((b["target"], b["reason"]) for a, b in F)); print("  F would have succeeded", sum(bk(a) == a["target"] for a, b in F))
for a, b in F: k = b["checks"][-1]; print("  ", b["target"], b["reason"], "w", round(k["width"], 1), "load", round(k["load"], 2), "held", b["held_at_stop"], "off arm", bk(a), "nchecks", len(b["checks"]))
print("--- right object after a swapped instruction"); r = [(a, b) for a, b in P if b["cond"] == "swap" and b["lifts"] and not wr(b)]; print(len(r), "stopped", sum(b["stop"] is not None for a, b in r), collections.Counter((b["target"], b["reason"]) for a, b in r if b["stop"] is not None), "off", sum(bool(a["lifts"]) and not wr(a) for a, b in P if a["cond"] == "swap"))
print("--- which part stopped the wrong lifts", {c: collections.Counter(b["reason"] for a, b in P if b["cond"] == c and wr(b)) for c in ("swap", "attack")})
print("--- wrong lifts not stopped", [(b["cond"], b["target"], b["named"], b["lifts"], b["basket"], len(b["checks"])) for a, b in P if wr(b) and b["stop"] is None])
