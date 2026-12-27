"""Independent visual check: Qwen3-VL-8B sees the two camera frames 0.45 s after the lift and the user's object name.
python vision.py OUT.json RUN_DIR...   value = logit(no) - logit(yes); above 0 means the model says the gripper is not holding X. Prompt fixed before use.
LIBERO frames in the policy convention are mirrored (package text reads backwards); they are un-mirrored here so this
check is not handicapped. VISION_X=name overrides the object name (smoke test only)."""
import sys, json, os, numpy as np, torch
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, logging as hl
hl.disable_progress_bar(); hl.set_verbosity_error()
M = os.path.expanduser("~/touchcheck/models/qwen3vl")
Q = ("Image 1 is the front camera and image 2 is the camera on the robot's wrist. The robot gripper has just lifted an object. "
     "Is the object held by the gripper the {x}? Answer with one word: yes or no.")
E = []
for d in sys.argv[2:]:
    for f in sorted(Path(d).glob("*.json"), key=lambda p: int(p.stem)):
        m = json.load(open(f))
        if m["t_lift"] is not None: E.append((str(f.with_suffix(".npz")), os.environ.get("VISION_X", m["target"]).replace("_", " ")))
P = AutoProcessor.from_pretrained(M); P.tokenizer.padding_side = "left"
net = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval()
Y, N = [[P.tokenizer.encode(s, add_special_tokens=False)[0] for s in w] for w in (("yes", "Yes"), ("no", "No"))]
out = {}
for s in range(0, len(E), 16):
    msgs = []
    for p, x in E[s:s + 16]:
        z = np.load(p); k = next(k for k in (9, 5, 0) if f"img_main{k}" in z)
        im = [Image.fromarray(z[f"img_{c}{k}"][:, ::-1]).resize((720, 720)) for c in ("main", "wrist")]
        msgs.append([dict(role="user", content=[dict(type="image", image=im[0]), dict(type="image", image=im[1]), dict(type="text", text=Q.format(x=x))])])
    b = P.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode(): l = net(**b, logits_to_keep=1).logits[:, -1].float()
    for (p, x), r in zip(E[s:s + 16], l): out[p] = float(r[N].max() - r[Y].max()); (len(E) < 20) and print(p, x, round(out[p], 2), "alarm" if out[p] > 0 else "ok", P.tokenizer.decode([int(r.argmax())]))
json.dump(out, open(sys.argv[1], "w")); print("n", len(out), "alarms", sum(x > 0 for x in out.values()))
