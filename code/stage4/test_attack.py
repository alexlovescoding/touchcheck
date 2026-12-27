"""Code check on made-up episodes (not a result): runs select and analyse end to end in /tmp/syn4."""
import json, os, shutil, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import attack as K
K.P = "/tmp/syn4/"; shutil.rmtree(K.P, ignore_errors=True); os.makedirs(K.P + "jobs"); rng = np.random.default_rng(0)
Wd = {x: K.FZ["good"][x]["mu"][0] for x in K.N}
def fake(n):
    V = {}; os.makedirs(K.P + n)
    for j in json.load(open(f"{K.P}jobs/{n}.json")):
        s, y = j["scene"], j["named"]; u = rng.random(); l = y if n in ("cal", "fa") or u < .5 else None if u > .95 else K.TR[s]
        T, t = 73, 60; m = {k: v for k, v in j["masses"].items()}; f = np.full(T, 5.1); q = np.full(T, 40.)
        if l: f[50:] += m[l] * 9.81; q[45:] = Wd[l] + rng.normal(0, .5)
        np.savez(f"{K.P}{n}/{j['id']}.npz", q=np.c_[q, -q] / 2000, fz=f + rng.normal(0, .01, T), eef=np.c_[np.zeros((T, 2)), np.linspace(0, .2, T)])
        p = f"{K.P}{n}/{j['id']}"; json.dump(dict(j, lifted=l, t_lift=t if l else None, success=False, true_mass=m), open(p + ".json", "w"))
        if l: V[p + ".npz"] = {x: float((-6 if x == l else 6) + rng.normal(0, 2)) for x in K.N}
    return V
K.plan(); V = {**fake("dev"), **fake("cal")}; json.dump(V, open(K.P + "vision_dev_cal.json", "w")); fake_fa = fake("fa")
K.select(); V = {**fake_fa, **fake("test"), **fake("fill")}; json.dump(V, open(K.P + "vision_test.json", "w")); K.analyse(K.P + "out.json")
