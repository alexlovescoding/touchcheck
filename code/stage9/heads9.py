"""SHA-256 of model.safetensors for every listed repo, from the HEAD response only."""
import json, os
from concurrent.futures import ThreadPoolExecutor
from hub9 import *
P = json.load(open("population.json"))["models"]; pace = Pace(5.5)
done = {json.loads(l)["id"] for l in open("heads.jsonl")} if os.path.exists("heads.jsonl") else set()
todo = [m for m in P if not m.get("gated") and m["id"] not in done and any(s["rfilename"] == "model.safetensors" for s in m.get("siblings", []))]
print("todo", len(todo), flush=True); out = open("heads.jsonl", "a", buffering=1)
def one(m):
    s, h, _ = call(url(m["id"], "model.safetensors"), pace, head=True)
    return dict(id=m["id"], status=s, sha=(h.get("x-linked-etag") or h.get("etag") or "").strip('W/"'), size=h.get("x-linked-size"))
with ThreadPoolExecutor(6) as ex:
    for i, r in enumerate(ex.map(one, todo), 1):
        out.write(json.dumps(r) + "\n")
        if i % 1000 == 0: print(i, flush=True)
print("DONE", flush=True)
