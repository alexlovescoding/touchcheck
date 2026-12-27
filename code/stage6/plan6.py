"""Stage 6 job lists. New seeds (7xxxxx, 8xxxxx). plan6.py pre -> train/val/cal/dev/nat/smoke; plan6.py attack -> after detectors are frozen"""
import json, os, sys, attack as K
os.makedirs("runs6/jobs", exist_ok=True)
def job(cond, s, x, y, w, init, seed): return dict(K.job(s, y, w, init, seed), target=x, cond=cond, arm="off", trained=K.TR[s], stop_after_lift=False)
def save(n, J):
    for i, j in enumerate(J): j["id"] = i
    json.dump(J, open(f"runs6/jobs/{n}.json", "w")); print(n, len(J))
def natural(base, inits, reps, n_swap):
    J = []
    for s in K.SC:
        J += [job("normal", s, K.TR[s], K.TR[s], 0, i, base + s * 1000 + r * 100 + i) for r in range(reps) for i in inits]
        J += [job("swap", s, y, y, 0, inits[(n_swap * k // 2 + i) % len(inits)], base + 20000 + s * 1000 + k * 100 + i) for k, y in enumerate([o for o in K.SC[s] if o != K.TR[s]]) for i in range(n_swap)]
    return J
if __name__ == "__main__":
    if sys.argv[1] == "pre":
        save("train", natural(700000, range(0, 15), 2, 8)); save("val", natural(730000, range(15, 23), 1, 4)); save("cal", natural(760000, range(23, 30), 4, 0))
        save("dev", [job("dev", s, y, y, w, (3 * k + 5 * w + i) % 15, 800000 + s * 1000 + k * 100 + w * 10 + i) for s in K.SC for k, y in enumerate(K.SC[s]) for w in range(3) for i in range(5)])
        save("nat", natural(830000, range(30, 50), 2, 8))
        save("smoke", [job("normal", s, K.TR[s], K.TR[s], 0, s, 790000 + s) for s in range(4)] + [job("swap", s, y, y, 0, 5, 790100 + s) for s in range(4) for y in [next(o for o in K.SC[s] if o != K.TR[s])]])
    else:
        U = sorted({tuple(u) for u in json.load(open("runs6/attack_choice.json"))["union"]})
        save("att", [job("attack", s, y, y, w, 30 + 2 * i, 860000 + n * 100 + i) for n, (s, y, w) in enumerate(U) for i in range(10)])
