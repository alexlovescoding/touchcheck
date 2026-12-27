"""Full run: python run.py OUTPUT.npz   (240 grasps per object: 80 ref, 80 calibration, 80 test)"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import sim
from objects import NAMES
sim.DT = 0.001; N = 240
def one(a):
    i, n = a; rng = np.random.default_rng([2026, i]); R = []
    for _ in range(N):
        t = sim.draw(n, rng); r = sim.grasp(t)
        R.append((r["w5"], r["w10"], r["wl"], r["load"], t["alt"], r["ok"], t["m"], r["tac"], r["f10"]))
    return [np.array(x) for x in zip(*R)]
if __name__ == "__main__":
    s = time.time()
    with Pool(2) as p: out = p.map(one, list(enumerate(NAMES)), chunksize=1)
    K = ("w5", "w10", "wl", "load", "alt", "ok", "m", "tac", "f10")
    np.savez_compressed(sys.argv[1], names=np.array(NAMES), **{k: np.stack([o[j] for o in out]) for j, k in enumerate(K)})
    print("minutes", round((time.time() - s) / 60, 1))
