"""Classify the sampled repos by the rules in TASK8.md. Follows LeRobot's _apply_transform: unknown key -> returned unchanged."""
import collections, json, math, os, struct, sys
import numpy as np
NEED = dict(MEAN_STD=("mean", "std"), MIN_MAX=("min", "max"), QUANTILES=("q01", "q99"), QUANTILE10=("q10", "q90"))
DT = dict(F32="<f4", F64="<f8", F16="<f2", I64="<i8", I32="<i4", U8="u1", BOOL="?")
def tensors(p):
    b = open(p, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n]); o = {}
    for k, v in h.items():
        if k != "__metadata__" and v["dtype"] in DT: o[k] = np.frombuffer(b[8 + n:][v["data_offsets"][0]:v["data_offsets"][1]], DT[v["dtype"]]).astype(float)
    return o
def step(d, fn, reg):
    """-> (state, info): state in no_file, unreadable, no_step, other_step, ok"""
    if not os.path.exists(f"{d}/{fn}"): return "no_file", None
    try: S = json.load(open(f"{d}/{fn}", encoding="utf8"))["steps"]
    except Exception: return "unreadable", None
    s = [x for x in S if x.get("registry_name") == reg or str(x.get("class", "")).endswith(dict(normalizer_processor=".NormalizerProcessorStep", unnormalizer_processor=".UnnormalizerProcessorStep")[reg])]
    if not s: return ("other_step" if any("normal" in str(x.get("registry_name") or x.get("class")) for x in S) else "no_step"), None
    s = s[0]; f = s.get("state_file")
    if f and not os.path.exists(f"{d}/{f}"): return "unreadable", None
    try: return "ok", (s["config"], tensors(f"{d}/{f}") if f else {})
    except Exception: return "unreadable", None
def judge(info, typ, key):
    c, t = info; m = (c.get("norm_map") or {}).get(typ, "IDENTITY")
    if m == "IDENTITY": return "identity"
    st = {k.rsplit(".", 1)[1]: v for k, v in t.items() if "." in k and k.rsplit(".", 1)[0] == key}
    if not st: return "silent"
    return "normal" if all(n in st for n in NEED.get(m, ())) else "raises"
def stats(info, key): return {k.rsplit(".", 1)[1]: v for k, v in info[1].items() if "." in k and k.rsplit(".", 1)[0] == key}
def odd(s):
    r = []
    if any(not np.isfinite(v).all() for v in s.values()): r.append("nonfinite")
    if "std" in s and (s["std"] <= 0).any(): r.append("std_zero")
    for a, b in (("min", "max"), ("q01", "q99"), ("q10", "q90")):
        if a in s and b in s and s[a].shape == s[b].shape and (s[a] > s[b]).any(): r.append("order")
    return r
def near(a, b, tol=.05):
    if any(x not in s for s in (a, b) for x in ("mean", "std")) or a["mean"].shape != b["mean"].shape: return None
    sd = np.maximum(np.abs(b["std"]), 1e-6); return bool((np.abs(a["mean"] - b["mean"]) <= tol * sd).all() and (np.abs(a["std"] - b["std"]) <= tol * sd).all())
def wilson(k, n, z=1.959964):
    if not n: return None
    p = k / n; d = 1 + z * z / n; c = p + z * z / 2 / n; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return [round(100 * x, 2) for x in (p, (c - h) / d, (c + h) / d)]
def one(i, root="files"):
    d = f"{root}/" + i.replace("/", "__"); M = json.load(open(d + "/meta.json", encoding="utf8")); r = dict(id=i, downloads=M["downloads"], created=M["created"])
    try: cfg = json.load(open(d + "/config.json", encoding="utf8"))
    except Exception: cfg = {}
    r["type"] = cfg.get("type"); a, ai = step(d, "policy_postprocessor.json", "unnormalizer_processor"); b, bi = step(d, "policy_preprocessor.json", "normalizer_processor")
    r["action"] = judge(ai, "ACTION", "action") if a == "ok" else a
    r["state"] = ("no_state" if "observation.state" not in (bi[0].get("features") or {}) else judge(bi, "STATE", "observation.state")) if b == "ok" else b
    r["failed_fetch"] = any(v not in (200, 404) for k, v in M["status"].items() if k != "dataset_stats")
    if ai:
        s = stats(ai, "action"); r["odd"] = odd(s); r["prefixed"] = any(k.rsplit(".", 1)[0] != "action" and "action" in k for k in ai[1]); r["mode"] = (ai[0].get("norm_map") or {}).get("ACTION")
        if bi:
            q = stats(bi, "action"); r["copies_agree"] = None if not s or not q else all(k in q and q[k].shape == s[k].shape and np.allclose(q[k], s[k], rtol=1e-4, atol=1e-6, equal_nan=True) for k in s)
    try: T = json.load(open(d + "/train_config.json", encoding="utf8"))
    except Exception: T = {}
    T = T if isinstance(T, dict) else {}; D = T.get("dataset"); D = D if isinstance(D, dict) else {}; r["train_config"] = bool(T); r["dataset"] = D.get("repo_id") if isinstance(D.get("repo_id"), str) else None; r["dataset_pinned"] = bool(D.get("revision"))
    r["relative"] = "relative" in json.dumps(cfg).lower() and any(cfg.get(k) for k in cfg if "relative" in k)
    r["vs_dataset"] = "uncheckable"
    if ai and r["action"] == "normal" and os.path.exists(d + "/dataset_stats.json") and not r["relative"]:
        try: z = {k: np.asarray(v, float).ravel() for k, v in json.load(open(d + "/dataset_stats.json"))["action"].items()}; n = near(stats(ai, "action"), z); r["vs_dataset"] = {True: "match", False: "differs", None: "uncheckable"}[n]
        except Exception: pass
    low = [n.lower() for n in M["names"]]; r["signature"] = any(n.endswith((".sig", ".sigstore", ".asc", ".minisig")) or "sha256sum" in n or "checksum" in n or n.endswith("manifest.json") for n in low)
    r["base_tag"] = any(t.startswith("base_model:") for t in M["tags"] or [])
    return r
if __name__ == "__main__":
    S = json.load(open("sample.json")); out = {}
    for g in ("random", "top"):
        R = [one(i) for i in S[g] if os.path.exists("files/" + i.replace("/", "__") + "/meta.json")]; n = len(R); C = lambda k: dict(collections.Counter(str(r.get(k)) for r in R).most_common())
        j = [r for r in R if r["action"] in ("normal", "silent")]; js = [r for r in R if r["state"] in ("normal", "silent")]; v = [r for r in R if r["vs_dataset"] != "uncheckable"]; ok = [r for r in R if r["action"] == "normal"]
        out[g] = dict(n=n, fetch_failed=sum(r["failed_fetch"] for r in R), action=C("action"), state=C("state"), action_silent=wilson(sum(r["action"] == "silent" for r in j), len(j)), judged=len(j), state_silent=wilson(sum(r["state"] == "silent" for r in js), len(js)), state_judged=len(js),
            odd=dict(collections.Counter(x for r in ok for x in set(r["odd"]))), copies=C("copies_agree"), vs_dataset=C("vs_dataset"), checkable_of_normal=[len(v), len(ok)], differs=wilson(sum(r["vs_dataset"] == "differs" for r in v), len(v)), train_config=C("train_config"), dataset_pinned=C("dataset_pinned"), signature=C("signature"), base_tag=C("base_tag"), types=C("type"), silent_types=dict(collections.Counter(str(r["type"]) for r in R if r["action"] == "silent")), silent_prefixed=sum(bool(r.get("prefixed")) for r in R if r["action"] == "silent"))
        json.dump(R, open(f"rows_{g}.json", "w"), indent=0)
    json.dump(out, open("census.json", "w"), indent=1); print(json.dumps(out, indent=1))
