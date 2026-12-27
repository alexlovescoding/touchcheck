"""dry run of the whole chain on OLD GR00T episodes rewritten in the new format (in mock8/, never in runs8/). checks the machinery only"""
import json, os, glob, shutil, numpy as np
os.makedirs("runs8/jobs", exist_ok=True)
def conv(e):
    c2 = [dict(t0=c["t0"], t=c["t0"] + 9, truth=c["truth"], width=c["width"], load=c["load"], noisy=c["noisy"], scores=None if c["noisy"][1] < .5 else c["scores"], verdict=0) for c in e["checks"]]
    e["old"] = [dict(c, t=c["t0"] + 9) for c in e["checks"]]; e["checks"] = c2; e["reason"] = {"phys": "now"}.get(e["reason"], e["reason"]); return e
def put(name, L, src):
    os.makedirs("runs8/" + name, exist_ok=True)
    for i, e in enumerate(L): old = e["id"]; e = conv(e); e["id"] = i; json.dump(e, open(f"runs8/{name}/{i}.json", "w")); shutil.copy(f"{src}/{old}.npz", f"runs8/{name}/{i}.npz")
    json.dump([{k: e[k] for k in ("id", "scene")} for e in L], open(f"runs8/jobs/{name}.json", "w"))
R = lambda d: sorted((json.load(open(f)) for f in glob.glob(d + "/*.json")), key=lambda e: e["id"])
T = R("runs7/test"); on, off = T[1::2], T[0::2]
for p in ("pi", "gr"):
    put(p + "_cal", R("runs7/cal"), "runs7/cal"); put(p + "_dev", R("runs7/dev"), "runs7/dev"); ids = [i for i, e in enumerate(on) if e["stop"] is not None]; put(p + "_onX", [dict(e) for e in on], "runs7/test")
    os.makedirs(f"runs8/{p}_offX", exist_ok=True)
    for i in ids: e = conv(dict(off[i])); o = e["id"]; e["id"] = i; json.dump(e, open(f"runs8/{p}_offX/{i}.json", "w")); shutil.copy(f"runs7/test/{o}.npz", f"runs8/{p}_offX/{i}.npz")
    json.dump(ids, open(f"runs8/jobs/{p}_offX.json", "w"))
