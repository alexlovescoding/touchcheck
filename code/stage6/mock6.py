"""End-to-end check of safe6.py on made-up episodes with a known answer (writes runs6_mock/, not part of the result)."""
import os, json, sys, shutil; os.environ["S6_DIR"] = "runs6_mock/"
import numpy as np, safe6 as S, attack as K, plan6, loop
shutil.rmtree("runs6_mock", ignore_errors=True); os.makedirs("runs6_mock/jobs"); rng = np.random.default_rng(3); det = loop.detectors()
def make(n, J):
    os.makedirs(f"runs6_mock/{n}"); json.dump(J, open(f"runs6_mock/jobs/{n}.json", "w")); V = {}
    for i, j in enumerate(J):
        j = dict(j, id=i); wrong = j["cond"] != "normal" and rng.random() < .6; o = next(z for z in K.SC[j["scene"]] if z != j["named"]) if wrong else j["named"]; k = 15 + int(rng.integers(0, 5))
        f = rng.standard_normal((k, 2, 2, 1024)).astype(np.float16) * .3; f[:, :, :, K.N.index(o)] += 2; f[:, :, :, 20] += 2 * wrong        # lifted object, and "VLA does not follow its instruction"
        c = dict(t0=60, noisy=list(np.array(det[o]["phys"]["mu"])), truth=[o]); e = dict(j, lifts=[[o, 58]], basket=[o, k * 10 - 5], steps=k * 10 - 4, checks=[c]); V[f"{i}_0"] = {x: (-5. if x == o else 5.) for x in K.N}
        json.dump(e, open(f"runs6_mock/{n}/{i}.json", "w"), default=float); np.savez(f"runs6_mock/{n}/{i}.npz", feat=f)
    json.dump(V, open(f"runs6_mock/{n}/vision.json", "w"))
if __name__ == "__main__":
    for n in ("train", "val", "cal", "dev", "nat"): make(n, json.load(open(f"runs6/jobs/{n}.json")))
    S.GRID = [(k, h, "1", 1e-3, 1e-3) for k in S.KINDS for h in ("0", "c")]; fit = S.fit; S.fit = lambda *a: fit(*a, 60)
    S.grid(0, 1); S.final(); S.choose(); U = json.load(open("runs6_mock/attack_choice.json"))["union"]
    make("att", [plan6.job("attack", s, y, y, w, 30 + 2 * i, 860000 + n * 100 + i) for n, (s, y, w) in enumerate(map(tuple, U)) for i in range(10)]); S.analyse("runs6_mock/out.json")
