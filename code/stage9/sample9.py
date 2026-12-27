"""Small files of the random (1,500) and popular (500) groups, saved as fetched."""
import json, os, random
from concurrent.futures import ThreadPoolExecutor
from hub9 import *
P = [m for m in json.load(open("population.json"))["models"] if not m.get("gated")]
P.sort(key=lambda m: m["id"]); R = random.Random(20261227).sample(P, 1500); T = sorted(P, key=lambda m: (-(m.get("downloads") or 0), m["id"]))[:500]
json.dump(dict(random=[m["id"] for m in R], top=[m["id"] for m in T]), open("sample.json", "w"))
M = {m["id"]: m for m in R + T}; pace = Pace(4); os.makedirs("files", exist_ok=True)
def one(m):
    d = "files/" + m["id"].replace("/", "__"); os.makedirs(d, exist_ok=True)
    if os.path.exists(d + "/meta.json"): return
    names = [s["rfilename"] for s in m.get("siblings", [])]; st = {}
    want = [f for f in names if "/" not in f and (f in ("config.json", "train_config.json") or (f.startswith("policy_") and f.endswith(".json")) or (f.startswith("policy_") and "processor_step" in f and f.endswith(".safetensors")))]
    for f in want[:12]:
        s, h, b = call(url(m["id"], f), pace); st[f] = s
        if s == 200: open(f"{d}/{f}", "wb").write(b)
    ds = None
    try:
        ds = json.load(open(d + "/train_config.json"))["dataset"]; rid = ds.get("repo_id")
        if isinstance(rid, str) and "/" in rid and not rid.startswith("["):
            s, h, b = call(url(rid, "meta/stats.json", "datasets/", ds.get("revision") or "main"), pace); st["dataset_stats"] = s
            if s == 200: open(d + "/dataset_stats.json", "wb").write(b)
    except Exception: pass
    json.dump(dict(id=m["id"], names=names, status=st, tags=m.get("tags"), downloads=m.get("downloads"), created=m.get("createdAt"), modified=m.get("lastModified"), sha=m.get("sha")), open(d + "/meta.json", "w"))
with ThreadPoolExecutor(6) as ex:
    for i, _ in enumerate(ex.map(one, M.values()), 1):
        if i % 200 == 0: print(i, len(M), flush=True)
print("DONE", len(M), flush=True)
