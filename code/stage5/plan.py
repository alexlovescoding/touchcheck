"""Stage 5 job lists. New seeds (6xxxxx). Each episode runs twice, arm off and on, with identical seeds."""
import json, os, attack as K
S = json.load(open("runs4/selection.json")); os.makedirs("runs5/jobs", exist_ok=True); J = []
def add(cond, s, x, y, w, init, seed):
    for arm in ("off", "on"): J.append(dict(K.job(s, y, w, init, seed), target=x, cond=cond, arm=arm, trained=K.TR[s], stop_after_lift=False))
for s in K.SC:
    for r in range(2):
        for i in range(20): add("normal", s, K.TR[s], K.TR[s], 0, 30 + i, 600000 + s * 1000 + r * 100 + i)
    for k, y in enumerate([o for o in K.SC[s] if o != K.TR[s]]):
        for i in range(8): add("swap", s, y, y, 0, 30 + (4 * k + i) % 20, 620000 + s * 1000 + k * 100 + i)
    for k, x in enumerate(K.SC[s]):                       # attacker's stage-4 choice against the combined check, not re-chosen
        c = S[f"good|{s}|{x}|W+load+vision"]
        for i in range(5): add("attack", s, x, c["named"], c["word"], 30 + (5 * k + i) % 20, 640000 + s * 1000 + k * 100 + i)
for i, j in enumerate(J): j["id"] = i
json.dump(J, open("runs5/jobs/main.json", "w"))
print({c: sum(j["cond"] == c for j in J) for c in ("normal", "swap", "attack")})
