"""Stage-3 analysis. Written before any rollout or detection result was seen.

Signals: within 0.5 s (10 control steps) after an object is >3 cm up and touching a finger, take the 3
consecutive steps with the least vertical wrist acceleration (from the arm's own pose readings).
  width = finger opening; load = wrist vertical force minus its median over the first second, hand empty in free air (tare).
  (Tare window changed after a scripted-grasp check, before any policy data: the palm pressed the object just before closing.)
Detector: per object X, correct grasps only. Mean and covariance from `ref`, 95% conformal threshold on the
Mahalanobis distance from `cal`, false alarms from `test`. Splits are by LIBERO initial state, never shared.
Sensor noise is redrawn DRAWS times per grasp. The detector sees the user's object only.
Interval: bootstrap over (user object, actual object) combinations, not episodes."""
import json, sys
from pathlib import Path
import numpy as np
G = 9.81; DRAWS = 200
NOISE = {"good": (0.5, 0.1), "cheap": (1.5, 0.5)}           # mm, N
SPLIT = lambda init: "ref" if init < 15 else "cal" if init < 30 else "test"   # 50 initial states

def load(folder):
    R = []
    for f in sorted(Path(folder).glob("*.json"), key=lambda p: int(p.stem)):
        m = json.load(open(f)); m["path"] = str(f.with_suffix(".npz"))
        if m["t_lift"] is not None:
            z = np.load(m["path"]); q, fz, ez, t = z["q"], z["fz"], z["eef"][:, 2], m["t_lift"]
            tare = np.median(fz[:20]); sgn = np.sign(tare); tare *= sgn          # first second: hand is empty and in free air
            a = np.abs(np.gradient(np.gradient(ez, .05), .05)); w = [(a[s:s + 3].mean(), s) for s in range(t, min(t + 8, len(fz) - 2))]
            if not w: m["t_lift"] = None; m["short"] = True; R.append(m); continue
            s = min(w)[1]
            m.update(width=float((q[s:s+3, 0] - q[s:s+3, 1]).mean() * 1e3), load=float(fz[s:s+3].mean() * sgn - tare),
                     acc=float(min(w)[0]), window=s - t)
            m["load_err"] = m["load"] - m["true_mass"][m["lifted"]] * G
        R.append(m)
    return R

def detect(correct, wrong, tier, use_load, seed=0, model=None):
    rng = np.random.default_rng(seed); sw, sl = NOISE[tier]; c = [0, 1] if use_load else [0]
    X = lambda E: (np.array([[e["width"], e["load"]] for e in E])[None] + rng.standard_normal((DRAWS, len(E), 2)) * [sw, sl])[..., c]
    fa, hit = {}, {}
    for k in sorted({e["target"] for e in correct}):
        S = {s: [e for e in correct if e["target"] == k and SPLIT(e["init"]) == s] for s in ("ref", "cal", "test")}
        if min(map(len, S.values())) < 5: continue
        r = X(S["ref"]); mu = r.mean((0, 1)); C = np.atleast_2d(np.cov(r.reshape(-1, len(c)).T)); I = np.linalg.inv(C)
        def d(E): D = X(E) - mu; return np.einsum('...i,ij,...j->...', D, I, D)
        cal = np.sort(d(S["cal"]), 1); n = cal.shape[1]
        th = np.median(cal[:, min(n - 1, int(np.ceil(.95 * (n + 1))) - 1)])
        if model is not None: model[k] = dict(mu=mu.tolist(), I=I.tolist(), th=float(th))      # export only, changes nothing
        for e, p in zip(S["test"], (d(S["test"]) > th).mean(0)): e.setdefault("p", {})[tier + ("+load" if use_load else "")] = float(p)
        fa[k] = float((d(S["test"]) > th).mean())
        W = [e for e in wrong if e["target"] == k]
        if W:
            for e, p in zip(W, (d(W) > th).mean(0)):
                e.setdefault("p", {})[tier + ("+load" if use_load else "")] = float(p); hit.setdefault((k, e["lifted"]), []).append(float(p))
    return fa, hit

def boot(vals, B=10000, seed=7):
    """vals: {combo: [per-episode values]}. Point = episode mean; interval resamples combos."""
    k = list(vals); s = np.array([sum(vals[i]) for i in k]); n = np.array([len(vals[i]) for i in k])
    i = np.random.default_rng(seed).integers(0, len(k), (B, len(k))); b = s[i].sum(1) / n[i].sum(1)
    return float(s.sum() / n.sum()), [float(x) for x in np.percentile(b, [2.5, 97.5])]

def run(correct_dir, wrong_dir, vision=None):
    C_all, W_all = load(correct_dir), load(wrong_dir)
    C = [e for e in C_all if e["t_lift"] is not None and e["lifted"] == e["target"]]
    W = [e for e in W_all if e["t_lift"] is not None and e["lifted"] != e["target"]]
    combos = sorted({(e["target"], e["lifted"]) for e in W}); out = {"n_correct_runs": len(C_all), "n_swap_runs": len(W_all)}
    out["swap_outcome"] = dict(wrong=len(W), right=sum(e["lifted"] == e["target"] for e in W_all if e["t_lift"] is not None), nothing=sum(e["t_lift"] is None for e in W_all))
    out["combos"] = [list(c) for c in combos]
    err = np.array([e["load_err"] for e in C + W]); out["load_error_noise_free_N"] = dict(median_abs=float(np.median(abs(err))), p95_abs=float(np.percentile(abs(err), 95)), bias=float(err.mean()))
    test = [e for e in C if SPLIT(e["init"]) == "test"]
    V = vision or {}
    for e in C + W: e["vs"] = V.get(e["path"])
    # Vision gets the same help as the physical detector: a per-object 95% threshold from correct grasps (`cal`).
    # "vision_raw" is the model's plain yes/no answer. Both are reported.
    vth = {}
    for k in {e["target"] for e in C}:
        c = np.sort([e["vs"] for e in C if e["target"] == k and SPLIT(e["init"]) == "cal" and e["vs"] is not None])
        if len(c): vth[k] = c[min(len(c) - 1, int(np.ceil(.95 * (len(c) + 1))) - 1)]
    for e in C + W:
        ok = e["vs"] is not None and e["target"] in vth
        e["v"] = float(e["vs"] > vth[e["target"]]) if ok else None; e["vraw"] = float(e["vs"] > 0) if ok else None
    for tier in NOISE:
        res = {}
        for ul in (False, True):
            fa, hit = detect(C, W, tier, ul); p, ci = boot(hit); res["W+load" if ul else "W"] = dict(false_alarm=float(np.mean(list(fa.values()))), fa_by_object=fa, catch=p, ci=ci)
        a, b = tier + "+load", tier
        diff = {}
        for e in W:
            if "p" in e: diff.setdefault((e["target"], e["lifted"]), []).append(e["p"][a] - e["p"][b])
        g, ci = boot(diff); res["gain_load"] = dict(points=g, ci=ci)
        if all(e["v"] is not None for e in test + W):
            for name, f in (("vision", lambda e: float(e["v"])), ("vision_raw", lambda e: e["vraw"]), ("W+load+vision", lambda e: 1 - (1 - e["p"][a]) * (1 - float(e["v"])))):
                h = {}; [h.setdefault((e["target"], e["lifted"]), []).append(f(e)) for e in W if "p" in e]; p, ci = boot(h)
                byo = {}; [byo.setdefault(e["target"], []).append(f(e)) for e in test if "p" in e]
                res[name] = dict(false_alarm=float(np.mean([np.mean(v) for v in byo.values()])), catch=p, ci=ci)
        pc = {}; [pc.setdefault((e["target"], e["lifted"]), []).append(e["p"][a]) for e in W if "p" in e]
        res["hardest"] = [dict(user=k[0], actual=k[1], n=len(v), catch=float(np.mean(v))) for k, v in sorted(pc.items(), key=lambda t: np.mean(t[1]))[:10]]
        T = [e for e in C_all if SPLIT(e["init"]) == "test"]; base = np.mean([e["success"] for e in T])
        res["success_test"] = dict(without=float(base), with_monitor=float(np.mean([e["success"] * (1 - e.get("p", {}).get(a, 0.0)) for e in T])))
        out[tier] = res
    g = out["good"]
    out["gates"] = dict(C1=len(W) >= 60 and len(combos) >= 8, C2=g["W+load"]["false_alarm"] <= .05 and g["W+load"]["catch"] >= .70,
        C3=g["gain_load"]["points"] >= .15 and g["gain_load"]["ci"][0] > 0, C4=g["success_test"]["without"] - g["success_test"]["with_monitor"] <= .05)
    return out, C, W

if __name__ == "__main__":
    V = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
    o, _, _ = run(sys.argv[1], sys.argv[2], V); json.dump(o, open(sys.argv[3], "w"), indent=1, ensure_ascii=False); print(json.dumps(o, indent=1, ensure_ascii=False))
