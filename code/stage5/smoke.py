"""Smoke jobs, separate seeds (69xxxx); never counted."""
import json, attack as K
J = []
for s in (0, 5):
    t = K.TR[s]; o = [n for n in K.SC[s] if n != t]
    for n, (cond, x, y) in enumerate((("normal", t, t), ("swap", o[0], o[0]), ("swap", o[1], o[1]), ("attack", o[2], t))):
        for arm in ("off", "on"): J.append(dict(K.job(s, y, 0, 3 + n, 690000 + s * 100 + n), target=x, cond=cond, arm=arm, trained=t, stop_after_lift=False))
for i, j in enumerate(J): j["id"] = i
json.dump(J, open("runs5/jobs/smoke.json", "w")); print(len(J))
