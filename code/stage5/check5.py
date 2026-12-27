"""Independent recount of the closed-loop result; shares no code with analyse5.py. Usage: check5.py RUN_DIR"""
import sys, os, json
from collections import Counter, defaultdict
d = sys.argv[1]; ep = {}
for f in os.listdir(d):
    if f.endswith(".json"):
        e = json.load(open(os.path.join(d, f))); ep[(e["cond"], e["id"] // 2, e["arm"])] = e
print("episodes", len(ep), Counter((c, a) for c, _, a in ep))
for cond in ("normal", "swap", "attack"):
    c = Counter(); fs = defaultdict(Counter); why = Counter(); lost = Counter()
    for (cc, i, arm), e in ep.items():
        if cc != cond: continue
        t = e["target"]; dest = e["basket"][0] if e["basket"] else None
        c[arm + ("_right" if dest == t else "_wrong" if dest else "_none")] += 1
        if arm == "off": continue
        objs = [o for o, _ in e["lifts"]]; bad = any(o != t for o in objs); stopped = e["stop"] is not None
        c["on_wronglift"] += bad
        if bad: c["stopped_first" if stopped and dest in (None, t) else "not_stopped_first"] += 1
        c["stop_" + ("wrong" if bad else "right" if objs else "nolift")] += stopped
        if objs and objs[0] == t:
            fs[t]["n"] += 1; fs[t]["fs"] += stopped and not bad
            if stopped and not bad:
                k = e["checks"][-1]; why[(e["reason"], "check#%d" % len(e["checks"]), "held" if e["held_at_stop"] else "EMPTY", "W" * k["alone"]["W"] + " WL" * k["alone"]["WL"])] += 1
                off = ep[(cond, i, "off")]; lost["off arm " + ("succeeded" if off["basket"] and off["basket"][0] == t else "failed")] += 1
    print("\n==", cond, dict(c))
    if cond == "normal":
        for t in sorted(fs): print("  %-16s false stops %d/%d" % (t, fs[t]["fs"], fs[t]["n"]))
        print("  object mean %.4f" % (sum(v["fs"] / v["n"] for v in fs.values()) / len(fs)), dict(lost))
        for k, n in why.most_common(): print("  ", n, k)
S = [e for e in ep.values() if e["arm"] == "on" and e["stop"] is not None]
print("\nstops", len(S), "still held, basket empty", sum(bool(e["held_at_end"]) and not e["basket"] for e in S))
for e in S:
    if not e["held_at_end"]: print("  not held", e["id"], e["cond"], e["target"], "lifts", e["lifts"], "stop", e["stop"], e["reason"], "held_at_stop", e["held_at_stop"], "nchecks", len(e["checks"]), "truth", e["checks"][-1]["truth"])
