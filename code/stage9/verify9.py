"""TASK8 check of the classifier: up to 10 random 'silent' repos and 10 random 'normal' ones through LeRobot's own unnormaliser step (no weights, no repo code)."""
import json, random, sys, torch
from safetensors.torch import load_file
from lerobot.processor.normalize_processor import UnnormalizerProcessorStep
from lerobot.lerobot_types import TransitionKey
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "rows_random.json")); root = sys.argv[2] if len(sys.argv) > 2 else "files"; res = {}
for kind in ("silent", "normal"):
    L = sorted(r["id"] for r in R if r["action"] == kind); L = random.Random(20261227).sample(L, min(10, len(L))); same = 0; why = []
    for i in L:
        d = f"{root}/" + i.replace("/", "__"); S = json.load(open(d + "/policy_postprocessor.json", encoding="utf8"))["steps"]
        s = next(x for x in S if x.get("registry_name") == "unnormalizer_processor" or str(x.get("class", "")).endswith(".UnnormalizerProcessorStep"))
        try:
            st = UnnormalizerProcessorStep(**{k: v for k, v in s["config"].items() if k in ("features", "norm_map", "eps")})
            if s.get("state_file"): st.load_state_dict(load_file(f"{d}/{s['state_file']}"))
            n = s["config"]["features"].get("action", {}).get("shape", [6])[-1]; a = torch.linspace(-.9, .8, n)[None]; out = st({TransitionKey.ACTION: a.clone()})[TransitionKey.ACTION]
            eq = torch.equal(out.cpu().float(), a); same += eq; why.append("unchanged" if eq else "changed")
        except Exception as e: why.append(f"{type(e).__name__}: {str(e)[:90]}")
    res[kind] = dict(n=len(L), unchanged=same, outcomes=why)
print(json.dumps(res, indent=1)); json.dump(res, open("verify9.json", "w") if len(sys.argv) < 2 else sys.stderr)
