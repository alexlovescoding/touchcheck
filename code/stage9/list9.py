"""Stage 9: list public LeRobot policy repos (names, tags, downloads, file names only). Anonymous, read-only, paced."""
import json, re, time, urllib.request
def get(u):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-research-script"}), timeout=60) as r: return json.load(r), r.headers
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(60)
        except Exception: time.sleep(5)
    raise SystemExit("gave up " + u)
u = "https://huggingface.co/api/models?filter=lerobot&limit=1000&expand[]=siblings&expand[]=tags&expand[]=downloads&expand[]=createdAt&expand[]=lastModified&expand[]=gated&expand[]=sha"; out = []
while u:
    d, h = get(u); out += d; m = re.search(r'<([^>]+)>; rel="next"', h.get("Link") or ""); u = m and m.group(1); print(len(out), flush=True); time.sleep(.7)
json.dump(dict(taken=time.strftime("%Y-%m-%dT%H:%M:%S%z"), models=out), open("population.json", "w")); print("repos", len(out), "gated", sum(bool(m.get("gated")) for m in out))
