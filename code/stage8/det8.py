"""Second version of the check (TASK7.md). Used by the live loop and by every offline count, so both apply the same rule."""
import json, numpy as np, attack as K
N = K.N; NOISE = np.array([.5, .1]); H, UNI, SMIN, LAM = 1.2, .05, .12, .3
EMPTY, AGAIN, SURE, OUT, Q = .5, 10, 10., 4.5, .99
T_CHECK, T_VISION, RISE = 9, 10, .03
GRID = np.arange(-5, 100, .1)
def fit(G):
    """G: object -> list of (width mm, load N) of correct grasps"""
    D = {}
    for o in N:
        w, l = np.array(G[o], float).T; k = np.exp(-.5 * ((GRID[:, None] - w) / H) ** 2).sum(1) / len(w) / H / np.sqrt(2 * np.pi)
        D[o] = dict(lw=np.log((1 - UNI) * k + UNI / 85).tolist(), mu=float(l.mean()), sd=max(SMIN, float(np.hypot(l.std(), NOISE[1]))), n=len(w))
    return D
def logp(D, X): return np.stack([np.interp(X[..., 0], GRID, D[o]["lw"]) - .5 * ((X[..., 1] - D[o]["mu"]) / D[o]["sd"]) ** 2 - np.log(D[o]["sd"]) for o in N], -1)
def vis(S):
    """logged vision score of n is (best other logit - logit of n); gives back logits up to a constant"""
    v = np.array([S[n] for n in N]); return np.where(v == v.min(), 0., -v)
def score(D, X, x, S=None, drop=None):
    """drop: leave this product out of the library (test of an unknown product)"""
    q = logp(D, X) + (LAM * vis(S) if S is not None else 0); i = N.index(x); rest = [j for j, n in enumerate(N) if j != i and n != drop]; return q[..., rest].max(-1) - q[..., i]
def verdict(D, T, X, x, S, drop=None):
    """X (..., 2) noisy readings that are not an empty hand. 2 = stop now, 1 = stop when the vision answer is in, 0 = pass; and the margin over the threshold"""
    p, f = score(D, X, x, drop=drop), score(D, X, x, S, drop); now = (p > SURE) | (np.abs(X[..., 1] - D[x]["mu"]) > OUT * D[x]["sd"]); return np.where(now, 2, np.where(f > T[x], 1, 0)), f - T[x]
def first_alarm(D, T, checks, x, seed=None, draws=None, drop=None, steps=10 ** 9):
    """step of the first alarm for each noise draw (inf = none) and the largest margin seen. draws=None uses the logged noisy reading, as the live monitor did"""
    n = draws or 1; best = np.full(n, np.inf); m = np.full(n, -99.); r = None if draws is None else np.random.default_rng([44, seed])
    for c in checks:
        X = np.array([c["noisy"]]) if draws is None else np.array([c["width"], c["load"]]) + r.standard_normal((n, 2)) * NOISE
        if c["scores"] is None: continue          # judged empty when it ran; looked at again half a second later
        v, g = verdict(D, T, X, x, c["scores"], drop); full = X[:, 1] >= EMPTY; t = c["t"]
        best = np.minimum(best, np.where(full & (v == 2), t, np.where(full & (v == 1) & (t + T_VISION < steps), t + T_VISION, np.inf))); m = np.where(full, np.maximum(m, np.where(v == 2, 99, g)), m)
    return best, m
def thresholds(D, C, draws=200):
    """C: object -> list of (width, load, vision scores) of correct grasps in the new calibration episodes"""
    T = {}
    for x in N:
        r = np.random.default_rng(61); Z = np.stack([score(D, np.array([w, l]) + r.standard_normal((draws, 2)) * NOISE, x, S) for w, l, S in C[x]], 1); T[x] = max(0., float(np.median(K.quant(Z, Q))))
    return T
def load(): return json.load(open("runs8/library.json")), json.load(open("runs8/thresholds.json"))
