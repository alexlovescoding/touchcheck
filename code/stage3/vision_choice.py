"""EXPLORATORY stronger visual check, added after the main result: Qwen3-VL picks the held product from the ten names.
Score for user object X = best other option's logit minus X's logit, so one pass covers every X. python vision_choice.py OUT.json"""
import json, os, sys, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from masses import R
N = sorted(R); L = "ABCDEFGHIJ"; M = os.path.expanduser("~/touchcheck/models/qwen3vl")
Q = ("Image 1 is the front camera and image 2 is the camera on the robot's wrist. The robot gripper has just lifted an object. "
     "Which product is held by the gripper? " + " ".join(f"{l}. {n.replace('_', ' ')}" for l, n in zip(L, N)) + " Answer with one letter.")
E = []
D = sys.argv[2:] or ["runs/correct_R", "runs/swap_R"]          # stage 4 passes its own folders: every lifted episode is scored
for d in D:
    for i in sorted(int(f[:-5]) for f in os.listdir(d) if f.endswith(".json")):
        m = json.load(open(f"{d}/{i}.json"))
        if m["t_lift"] is not None and (len(sys.argv) > 2 or (d.endswith("swap_R") and m["lifted"] != m["target"] or d.endswith("correct_R") and m["init"] >= 15)): E.append(f"{d}/{i}.npz")
P = AutoProcessor.from_pretrained(M); P.tokenizer.padding_side = "left"
net = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval()
T = [P.tokenizer.encode(l, add_special_tokens=False)[0] for l in L]; out = {}
for s in range(0, len(E), 8):
    ms = []
    for p in E[s:s + 8]:
        z = np.load(p); k = next(k for k in (9, 5, 0) if f"img_main{k}" in z)
        ms.append([dict(role="user", content=[dict(type="image", image=Image.fromarray(z[f"img_{c}{k}"][:, ::-1])) for c in ("main", "wrist")] + [dict(type="text", text=Q)])])
    b = P.apply_chat_template(ms, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode(): l = net(**b, logits_to_keep=1).logits[:, -1].float()[:, T].cpu().numpy()
    for p, r in zip(E[s:s + 8], l): out[p] = {n: float(np.delete(r, j).max() - r[j]) for j, n in enumerate(N)}
json.dump(out, open(sys.argv[1], "w")); print("done", len(out))
