"""Pipeline check with a scripted top grasp (no policy): does the wrist force recover the known mass?"""
import sys, os, json, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout, masses
from pathlib import Path
def one(a):
    scene, name, cfg, out, k = a; x, y = mp.Pipe()
    import threading; th = threading.Thread(target=rollout.worker, args=(y,), daemon=True); th.start(); st = dict(phase=0, n=0)
    while True:
        kind, v = x.recv()
        if kind == "next": x.send(dict(id=k, scene=scene, instr="", target=name, init=0, seed=0, cfg=cfg, scripted=1,
                                       masses={n: m[0] / 1000 for n, m in masses.R.items()} if cfg == "R" else {}))
        elif kind == "act":
            obs, *_, P = v; e = obs["observation.state"][:3]; p = P[name + "_1"]; A = np.zeros((10, 7)); A[:, 6] = -1
            if st["phase"] == 0: tgt = p + [0, 0, .10]
            elif st["phase"] == 1: tgt = p + [0, 0, .015]
            else: tgt = st["g"] + [0, 0, .25]
            err = tgt - e; A[:, :3] = np.clip(err * (5 if st["phase"] < 2 else 2.0), -.8, .8)
            if st["phase"] >= 2: A[:, 6] = 1
            if st["phase"] == 2 and st["n"] == 0: A[:, :3] = 0
            st["n"] += 1
            if (st["phase"] < 2 and np.linalg.norm(err) < .012) or (st["phase"] < 2 and st["n"] > 9): st.update(phase=st["phase"] + 1, n=0, g=e.copy())
            x.send(A.astype(np.float32))
        elif kind == "done":
            m, r, f = v; np.savez(f"{out}/{k}.npz", **r, **{"img_" + q: i for q, i in f.items()}); json.dump(m, open(f"{out}/{k}.json", "w")); return None
        else: return v[1]
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    J = [(0, "alphabet_soup"), (5, "tomato_sauce"), (7, "milk"), (9, "orange_juice")]
    J = [(s, n, c, out, i) for i, (s, n, c) in enumerate((s, n, c) for s, n in J for c in "DR")]
    with mp.get_context("spawn").Pool(8) as p:
        for e in p.imap(one, J): e and print(e)
    import analyse3
    for e in analyse3.load(out): print(e["scene"], e["target"], e["cfg"], "lifted", e["lifted"], "t", e["t_lift"], "grip_kg", round(e["grip_mass"], 3), "mass_g", round(e["true_mass"][e["target"]] * 1000, 1), {k: round(e[k], 3) for k in ("width", "load", "load_err", "acc") if k in e})
