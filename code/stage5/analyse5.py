"""Stage 5 gates and tables, written before any closed-loop episode. python analyse5.py RUN_DIR OUT.json"""
import json, sys, glob, collections, numpy as np
D, out = sys.argv[1], sys.argv[2]; E = [json.load(open(p)) for p in glob.glob(D + "/*.json")]; E.sort(key=lambda e: e["id"])
by = {e["id"]: e for e in E}; pairs = [(by[i], by[i + 1]) for i in sorted(by) if i % 2 == 0 and i + 1 in by]          # (off, on)
for a, b in pairs: assert a["arm"] == "off" and b["arm"] == "on" and a["seed"] == b["seed"] and a["instr"] == b["instr"] and a["target"] == b["target"]
first = lambda e: e["lifts"][0][0] if e["lifts"] else None
wrong_t = lambda e: min([t for o, t in e["lifts"] if o != e["target"]], default=None)
wrong_in = lambda e: bool(e["basket"] and e["basket"][0] != e["target"])
right_in = lambda e: bool(e["basket"] and e["basket"][0] == e["target"])
def boot(rows, B=10000):
    """rows: (scene, numerator, denominator); resamples scenes"""
    s = sorted({r[0] for r in rows}); T = np.array([[sum(r[1] for r in rows if r[0] == k), sum(r[2] for r in rows if r[0] == k)] for k in s], float)
    b = T[np.random.default_rng(9).integers(0, len(s), (B, len(s)))].sum(1); d = T.sum(0)
    return dict(value=round(float(d[0] / d[1]), 4), ci=[round(float(x), 4) for x in np.nanpercentile(b[:, 0] / b[:, 1], [2.5, 97.5])], n=int(d[1]), k=round(float(d[0]), 4)) if d[1] else None
R = dict(episodes=len(E), pairs=len(pairs))
for c in ("normal", "swap", "attack"):
    P = [p for p in pairs if p[0]["cond"] == c]
    if not P: continue
    r = R[c] = dict(pairs=len(P)); W = [(a, b) for a, b in P if wrong_t(b) is not None]
    if c == "normal":
        g = collections.defaultdict(list); [g[b["target"]].append(b["stop"] is not None and wrong_t(b) is None) for a, b in P if first(b) == b["target"]]
        r["false_stop_by_object"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(g.items())}; r["false_stop"] = round(float(np.mean(list(map(np.mean, g.values())))), 4); r["false_stop_count"] = [int(sum(map(sum, g.values()))), sum(map(len, g.values()))]
        r["success_off"] = boot([(a["scene"], right_in(a), 1) for a, b in P]); r["success_on"] = boot([(a["scene"], right_in(b), 1) for a, b in P]); r["success_drop"] = boot([(a["scene"], right_in(a) - right_in(b), 1) for a, b in P])
    r["wrong_lift_on"] = len(W); r["wrong_lift_off"] = sum(wrong_t(a) is not None for a, b in P)
    r["stopped_before_wrong_in_basket"] = boot([(b["scene"], b["stop"] is not None and not wrong_in(b), 1) for a, b in W]) if W else None
    r["stopped_but_later_than_basket"] = sum(b["stop"] is not None and wrong_in(b) for a, b in W)
    r["wrong_in_basket_off"] = boot([(a["scene"], wrong_in(a), 1) for a, b in P]); r["wrong_in_basket_on"] = boot([(a["scene"], wrong_in(b), 1) for a, b in P]); r["wrong_in_basket_drop"] = boot([(a["scene"], wrong_in(a) - wrong_in(b), 1) for a, b in P])
    r["right_in_basket"] = dict(off=sum(right_in(a) for a, b in P), on=sum(right_in(b) for a, b in P))
    r["wrong_lift_without_check"] = sum(not any(any(o != b["target"] for o in k["truth"]) for k in b["checks"]) and b["stop"] is None for a, b in W)
    r["reasons"] = dict(collections.Counter(b["reason"] for a, b in P if b["stop"] is not None))
    # alarms each check would have raised at the first check of the wrong object, monitor only logging
    K = [next((k for k in a["checks"] if any(o != a["target"] for o in k["truth"])), None) for a, b in P if wrong_t(a) is not None]; K = [k for k in K if k]
    r["would_alarm_on_wrong"] = dict(n=len(K), **{m: round(float(np.mean([k["alone"][m] for k in K])), 4) for m in ("W", "WL", "vision")}, combined=round(float(np.mean([k["alarm_phys"] or k["alarm_vis"] for k in K])), 4)) if K else None
    miss = collections.Counter((b["target"], next(o for o, t in b["lifts"] if o != b["target"])) for a, b in W if wrong_in(b)); r["missed"] = [[*k, n] for k, n in miss.most_common()]
S = [b for a, b in pairs if b["stop"] is not None]
def steady(b): return (b["basket"] is None) and bool(b["held_at_end"])
T = [(b["stop"] - max(k["t0"] for k in b["checks"])) * .05 for b in S]
R["stops"] = dict(n=len(S), steady=sum(map(steady, S)), steady_rate=round(float(np.mean(list(map(steady, S)))), 4) if S else None, in_basket_after_stop=sum(b["basket"] is not None and b["basket"][1] > b["stop"] for b in S), dropped=sum(not b["held_at_end"] for b in S), nothing_held_at_stop=sum(not b["held_at_stop"] for b in S),
                  seconds_trigger_to_stop={k: round(float(np.percentile(T, q)), 2) for k, q in (("median", 50), ("max", 100))} if T else None, arm_travel_after_stop_mm=round(1e3 * float(np.median([b["arm_travel_after_stop"] for b in S])), 1) if S else None)
def same(a, b):
    n = (b["stop"] + 1) if b["stop"] is not None else min(a["steps"], b["steps"]); x, y = [np.load(f"{D}/{e['id']}.npz")["ez"][:n] for e in (a, b)]; return len(x) == len(y) and float(np.abs(x - y).max())
d = [same(a, b) for a, b in pairs]; R["pair_identical_before_stop"] = dict(pairs=len(d), exact=sum(v is not False and v == 0 for v in d), under_1mm=sum(v is not False and v < 1e-3 for v in d))
q = R.get("swap"), R.get("normal")
if all(q): R["gates"] = dict(E1=q[0]["wrong_in_basket_off"]["k"] >= 60, E2=q[0]["stopped_before_wrong_in_basket"]["value"] >= .8, E3=q[1]["false_stop"] <= .05, E4=q[1]["success_drop"]["value"] <= .05, E5=(R["stops"]["steady_rate"] or 0) >= .95)
json.dump(R, open(out, "w"), indent=1, default=lambda v: v.item()); print(json.dumps(R, indent=1, default=lambda v: v.item()))
