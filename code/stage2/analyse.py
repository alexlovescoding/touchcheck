"""Detection analysis. Written before the full run's results were seen.
Primary metric: catch rate at 5% false alarms on ordered pairs whose nominal grasped widths differ by <= 3 mm.
PASS 1 (continue): WF or WFT beats W by >= 15 points with 95% interval above 0.
PASS 2 (keep "tactile"): WFT beats WF by >= 10 points with 95% interval above 0."""
import numpy as np
from scipy.spatial import cKDTree
from objects import OBJ, NAMES
P = 0.005; g = (np.arange(4) - 1.5) * P
TY, TZ = [a.ravel() for a in np.meshgrid(g, g, indexing="ij")]
TIERS = {"W": [0], "W+stiff": [0, 1], "W+load": [0, 2], "WF": [0, 1, 2], "W+tactile": [0] + list(range(3, 9)), "WFT": list(range(9))}
NOISE = {"good": dict(width=0.5, load=0.1, tax=0.05, gain=0.05), "cheap": dict(width=1.5, load=0.5, tax=0.05, gain=0.05)}

def features(R, c, rng):
    n = len(R["w5"]); e = lambda s: s * rng.standard_normal(n)
    w5, w10 = R["w5"] * 1e3 + e(c["width"]), R["w10"] * 1e3 + e(c["width"])
    T = R["tac"]; T = T * (1 + c["gain"] * rng.standard_normal(T.shape)) + c["tax"] * rng.standard_normal(T.shape)
    out = 0
    for s in (0, 1):
        p = np.clip(T[:, s], 0, None); q = p.sum(1) + 1e-9; cy, cz = p @ TY / q, p @ TZ / q
        out = out + np.c_[(p > .15).mean(1), np.sqrt(np.clip(p @ TY**2 / q - cy**2, 0, None)) * 1e3,
                          np.sqrt(np.clip(p @ TZ**2 / q - cz**2, 0, None)) * 1e3, p.max(1) / q, abs(cy) * 1e3, abs(cz) * 1e3] / 2
    return np.c_[w10, w5 - w10, R["load"] + e(c["load"]), out]

def matrices(D, c, seed):
    """D[name][split] -> raw arrays. Thresholds use correct grasps only, from a separate split."""
    rng = np.random.default_rng(seed); F = {a: {s: features(D[a][s], c, rng) for s in D[a]} for a in NAMES}
    res = {}
    for t, cols in TIERS.items():
        M = np.zeros((len(NAMES),) * 2)
        for i, a in enumerate(NAMES):
            ref = F[a]["ref"][:, cols]; mode = D[a]["ref"]["alt"]
            r = np.concatenate([ref[mode == v] - ref[mode == v].mean(0) for v in np.unique(mode)])
            S = np.atleast_2d(np.cov(r.T)); S = .9 * S + .1 * np.diag(np.diag(S)) + 1e-9 * np.eye(len(cols))
            A = np.linalg.inv(np.linalg.cholesky(S)).T; tree = cKDTree(ref @ A)
            sc = lambda X: tree.query(X[:, cols] @ A, k=5)[0].mean(1)
            cal = sc(F[a]["cal"]); th = np.sort(cal)[min(len(cal) - 1, int(np.ceil(.95 * (len(cal) + 1))) - 1)]
            for j, b in enumerate(NAMES): M[i, j] = (sc(F[b]["test"]) > th).mean()
        res[t] = M
    return res

def report(mean, boot=4000):
    n = len(NAMES); W0 = np.array([OBJ[a]["w"] for a in NAMES]); near = abs(W0[:, None] - W0) <= 3; off = ~np.eye(n, dtype=bool)
    out = {t: dict(false_alarm=np.diag(M).mean(), all_pairs=M[off].mean(), similar=M[off & near].mean(),
                   worst=np.where(off, M, 2).min(1).mean()) for t, M in mean.items()}
    r = np.random.default_rng(7); B = {k: [] for k in ("WF-W", "WFT-W", "WFT-WF")}
    for _ in range(boot):
        i = r.integers(0, n, n); I, J = np.meshgrid(i, i, indexing="ij"); s = (I != J) & near[I, J]
        for k in B: x, y = k.split("-"); B[k].append((mean[x] - mean[y])[I, J][s].mean())
    ci = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in B.items()}
    gain = {k: out[k.split("-")[0]]["similar"] - out[k.split("-")[1]]["similar"] for k in B}
    p1 = any(gain[k] >= .15 and ci[k][0] > 0 for k in ("WF-W", "WFT-W")); p2 = gain["WFT-WF"] >= .10 and ci["WFT-WF"][0] > 0
    return out, gain, ci, dict(pass1_continue=bool(p1), pass2_keep_tactile=bool(p2), n_similar_ordered=int((off & near).sum()))
