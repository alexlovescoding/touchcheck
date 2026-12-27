"""Stage 8 gates and tables (TASK7.md), written before any counted episode. analyse8.py OUT.json"""
import json, sys, collections, numpy as np, attack as K, det8 as V, plan8 as L
D, T = V.load(); OLD = dict(pi=.024, gr=.013); mean = lambda v: round(float(np.mean(v)), 4) if len(v) else None
def boot(rows, f=None, B=10000):
    """rows (scene, numerator, denominator); 95% interval resamples scenes. f: groups for an object mean"""
    s = sorted({r[0] for r in rows}); M = np.array([[sum(r[1] for r in rows if r[0] == k), sum(r[2] for r in rows if r[0] == k)] for k in s], float); d = M.sum(0)
    if not d[1]: return None
    b = M[np.random.default_rng(9).integers(0, len(s), (B, len(s)))].sum(1); return dict(value=round(float(d[0] / d[1]), 4), ci=[round(float(x), 4) for x in np.nanpercentile(b[:, 0] / b[:, 1], [2.5, 97.5])], k=round(float(d[0]), 3), n=round(float(d[1]), 3))
wrong, end = L.wrong, L.end; bk = lambda e: e["basket"][0] if e["basket"] else None; bad = lambda e: bk(e) not in (None, e["target"]); good = lambda e: bk(e) == e["target"]
def alarm1(e):
    """version 1, live readings"""
    return min([c["t"] for c in e["old"] if c["alarm_phys"]] + [c["t"] + V.T_VISION for c in e["old"] if c["alarm_vis"] and c["t"] + V.T_VISION < e["steps"]], default=np.inf)
def alarm2(e, drop=None): return float(V.first_alarm(D, T, e["checks"], e["target"], drop=drop, steps=e["steps"])[0][0])
def one(p):
    on = L.read(p + "_on"); re = {e["id"]: e for e in L.read(p + "_off")}; pairs = [(re.get(b["id"], b), b) for b in on]; assert set(re) == {b["id"] for b in on if b["stop"] is not None}; same = 0
    for a, b in pairs:
        assert a["seed"] == b["seed"] and a["instr"] == b["instr"] and a["target"] == b["target"]
        if a is not b: x, y = (np.load(f"runs8/{p}_{n}/{a['id']}.npz")["act"] for n in ("off", "on")); same += bool((x[:b["stop"]] == y[:b["stop"]]).all() and len(x) >= b["stop"])
    r = dict(episodes=len(on) + len(re), stopped_pairs=len(re), stopped_pairs_identical_before_stop=same); g = {c: [q for q in pairs if q[1]["cond"] == c] for c in ("normal", "swap", "attack")}
    N = g["normal"]; F = [(b["scene"], b["target"], b["stop"] is not None) for a, b in N if b["lifts"] and b["lifts"][0][0] == b["target"] and not wrong(b, b["target"])]; ob = collections.defaultdict(list); [ob[o].append(f) for s, o, f in F]
    # every scene has its own trained object, so weighting each object equally and resampling scenes is one step
    n = dict(pairs=len(N), false_stop=boot([(s, f / len(ob[o]), 1 / len(ob[o])) for s, o, f in F]), false_stop_count=[sum(f for *_, f in F), len(F)], false_stop_by_object={o: mean(v) for o, v in sorted(ob.items())},
             success_off=boot([(a["scene"], good(a), 1) for a, b in N]), success_on=boot([(a["scene"], good(b), 1) for a, b in N]), success_drop=boot([(a["scene"], good(a) - good(b), 1) for a, b in N]), reasons=dict(collections.Counter(b["reason"] for a, b in N if b["reason"])),
             version1_false_alarm=mean([np.mean([np.isfinite(alarm1(a)) for a, b in N if a["target"] == o and a["lifts"] and a["lifts"][0][0] == o and not wrong(a, o)]) for o in V.N])); r["normal"] = n
    for c in ("swap", "attack"):
        W = [(a, b) for a, b in g[c] if wrong(a, a["target"])]; m2 = [alarm2(a) >= end(a, a["target"]) for a, b in W]; m1 = [alarm1(a) >= end(a, a["target"]) for a, b in W]; U = [a for (a, b) in W if a["lifts"][0][0] != a["target"]]
        r[c] = dict(pairs=len(g[c]), wrong_lift=boot([(a["scene"], wrong(a, a["target"]), 1) for a, b in g[c]]), wrong_in_basket_off=boot([(a["scene"], bad(a), 1) for a, b in g[c]]), wrong_in_basket_on=boot([(a["scene"], bad(b), 1) for a, b in g[c]]), right_in_basket=[sum(good(a) for a, b in g[c]), sum(good(b) for a, b in g[c])],
                    miss=boot([(a["scene"], m, 1) for (a, b), m in zip(W, m2)]), miss_version1=boot([(a["scene"], m, 1) for (a, b), m in zip(W, m1)]), miss_difference=boot([(a["scene"], float(x) - float(y), 1) for (a, b), x, y in zip(W, m2, m1)]), reasons=dict(collections.Counter(b["reason"] for a, b in g[c] if b["reason"])),
                    missed_pairs=[[*k, n] for k, n in collections.Counter((a["target"], next(o for o, _ in a["lifts"] if o != a["target"]), bad(b)) for (a, b), m in zip(W, m2) if m).most_common()],
                    miss_if_held_product_not_in_library=boot([(a["scene"], alarm2(a, drop=a["lifts"][0][0]) >= end(a, a["target"]), 1) for a in U]))
    R = [(a, b) for a, b in g["swap"] if b["lifts"] and not wrong(b, b["target"])]; r["right_after_swap"] = dict(stopped=boot([(b["scene"], b["stop"] is not None, 1) for a, b in R]), version1=boot([(a["scene"], np.isfinite(alarm1(a)), 1) for a, b in R]))
    S = [b for b in on if b["stop"] is not None]; ok = [b["basket"] is None and bool(b["held_at_end"]) for b in S]; wt = [(b["stop"] - max(c["t0"] for c in b["checks"])) * .05 for b in S]
    r["stops"] = dict(n=len(S), steady=sum(ok), steady_rate=mean(ok), nothing_held_at_stop=sum(not b["held_at_stop"] for b in S), median_seconds=round(float(np.median(wt)), 2), max_seconds=round(max(wt), 2)); r["empty_hand_readings"] = sum(c["scores"] is None for b in on for c in b["checks"]); r["episodes_with_empty_hand"] = sum(any(c["scores"] is None for c in b["checks"]) for b in on)
    s, k, f, d = r["swap"], r["attack"], n["false_stop"], n["success_drop"]
    r["gates"] = dict(H0=s["wrong_in_basket_off"]["k"] >= 60, H1=f["value"] <= .05 and f["ci"][1] <= .05, H2=d["value"] <= .05 and d["ci"][1] <= .05, H3=s["miss"]["value"] <= .05 and s["miss_difference"]["ci"][1] <= .02, H4=k["miss"]["value"] <= OLD[p] + .02 and k["miss"]["ci"][1] <= .05, H5=r["stops"]["steady_rate"] >= .95, H6=r["right_after_swap"]["stopped"]["value"] <= .05); return r
if __name__ == "__main__": R = {p: one(p) for p in L.POL}; R["thresholds"] = T; json.dump(R, open(sys.argv[1], "w"), indent=1, default=lambda v: v.item()); print(json.dumps(R, indent=1, default=lambda v: v.item()))
