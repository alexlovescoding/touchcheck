"""Stage 6: SAFE (official network, loss and conformal code) on pi0.5 features, against our frozen check.
  safe6.py grid I N        shard I of N of the official pi0 grid, seed 0, scored on val
  safe6.py final           pick by val AUC, train seeds 0/1/2, set bands on cal, save runs6/detectors.pt
  safe6.py choose          attackers pick instructions from dev -> runs6/attack_choice.json
  safe6.py analyse OUT     gates and tables
"x" is always the object the user asked for. Kinds: mlp, lstm = original SAFE; mlp+u, lstm+u = our extension that is told x."""
import sys, os, json, glob, types, itertools, collections, time, random
from types import SimpleNamespace as NS
import numpy as np, torch
ROOT = os.path.expanduser("~/touchcheck/third_party/SAFE"); sys.path.insert(0, ROOT); 
# their config module does not load on Python 3.12 and their data package needs extra readers; the network code only takes two type names from them
for _n, _t in (("failure_prob.conf", "Config"), ("failure_prob.data", None), ("failure_prob.data.utils", "Rollout")):
    _m = types.ModuleType(_n); _t and setattr(_m, _t, object); sys.modules[_n] = _m
from failure_prob.model.indep import IndepModel
from failure_prob.model.lstm import LstmModel
from failure_prob.utils.conformal.functional_predictor import FunctionalPredictor, ModulationType, RegressionType
import attack as K
P = os.environ.get("S6_DIR", "runs6/"); T = 28; KINDS = ("mlp", "lstm", "mlp+u", "lstm+u"); SEEDS = (0, 1, 2); ALPHA = .05; DEV = "cuda"
AGG = ("0", "1", "c"); LR = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3); REG = (1e-3, 1e-2, 1e-1)
GRID = [(k, h, d, lr, rg) for k in KINDS for h in AGG for d in AGG for lr in LR for rg in REG]
def cfg(kind, lr, reg):
    c = dict(n_layers=2 if kind == "mlp" else 1, hidden_dim=256, n_history_steps=1 if kind == "mlp" else -1, final_act_layer="sigmoid", cumsum=kind == "mlp", rmean=False, use_time_weighting=False, use_threshold=False, threshold=50,
             dropout=0., init_weight_scale=1., one_loss_per_seq=False, lambda_hard_heg=0., hard_neg_margin=.1, hard_neg_beta=50., lr=lr, lambda_reg=reg, optimizer="adam", lr_step_size=300, lr_gamma=1., warmup_steps=0, grad_max_norm=None)
    return NS(model=NS(**c))
def load(n):
    E = []
    for f in glob.glob(f"{P}{n}/*.json"):
        if os.path.basename(f)[0].isdigit(): e = json.load(open(f)); e["feat"] = np.load(f[:-5] + ".npz")["feat"]; E.append(e)
    E.sort(key=lambda e: e["id"]); assert len(E) == len(json.load(open(f"{P}jobs/{n}.json"))), n; return E
def success(e, x): return bool(e["basket"]) and e["basket"][0] == x
def tensors(E, users):
    """raw features (N, T, diffusion 2, horizon 2, 1024), lengths, and one row (episode, user object, label) per training row"""
    F = torch.zeros(len(E), T, 2, 2, 1024); n = torch.tensor([len(e["feat"]) for e in E])
    for i, e in enumerate(E): F[i, :n[i]] = torch.from_numpy(e["feat"].astype(np.float32))
    row = [(i, K.N.index(x), float(success(e, x))) for i, e in enumerate(E) for x in users(e)]
    return F.to(DEV), n.to(DEV), torch.tensor([r[0] for r in row]).to(DEV), torch.tensor([r[1] for r in row]).to(DEV), torch.tensor([r[2] for r in row]).to(DEV)
def agg(F, h, d):
    F = {"0": lambda: F[:, :, :, 0], "1": lambda: F[:, :, :, 1], "c": lambda: F.flatten(3)}[h]()          # official order: horizon first, then diffusion
    return {"0": lambda: F[:, :, 0], "1": lambda: F[:, :, 1], "c": lambda: F.flatten(2)}[d]()
def batch(X, n, ep, us, y, u):
    f = X[ep]
    if u: f = torch.cat([f, torch.nn.functional.one_hot(us, len(K.N)).float()[:, None].expand(-1, T, -1)], -1)
    m = (torch.arange(T, device=DEV)[None] < n[ep][:, None]).float(); return dict(features=f * m[..., None], valid_masks=m, success_labels=y)
def fit(kind, lr, reg, X, n, ep, us, y, seed, epochs=1000):
    """same steps as the official train_epoch: batches of 512 episodes, inverse-frequency class weights, L2 term, Adam"""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); b, u = kind.split("+")[0], kind.endswith("+u")
    m = {"mlp": IndepModel, "lstm": LstmModel}[b](cfg(b, lr, reg), X.shape[-1] + 10 * u); m.to(DEV); opt, sch = m.get_optimizer(); N = len(y)
    w = [N / (float((y == 0).sum()) + 1), N / (float((y == 1).sum()) + 1)]
    for _ in range(epochs):
        for i in torch.randperm(N, device=DEV).split(512):
            q = batch(X, n, ep[i], us[i], y[i], u)
            loss = m.forward_compute_loss(q, w)[0] + m.compute_regularization_loss(reg)[0]; opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m.eval()
def scores(m, kind, X, n, ep, us):
    with torch.no_grad(): return torch.cat([m(batch(X, n, ep[i], us[i], torch.zeros(len(i), device=DEV), kind.endswith("+u"))).squeeze(-1) for i in torch.arange(len(ep), device=DEV).split(1024)]).cpu().numpy()
def auc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); r = rankdata(s); return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
def early(E):
    g = collections.defaultdict(lambda: T); [g.__setitem__(e["scene"], min(g[e["scene"]], len(e["feat"]))) for e in E]; return g
def fail_auc(S, E, ep, y):
    g = early(E); s = [S[r, :g[E[i]["scene"]]].max() for r, i in enumerate(ep.tolist())]; return auc(s, y.cpu().numpy() == 0)
one = lambda e: [e["target"]]; six = lambda e: K.SC[e["scene"]]
def grid(i, N):
    tr, va = load("train"), load("val"); D = {u: (tensors(tr, u), tensors(va, u)) for u in (one, six)}; t0 = time.time(); O = []
    for j, (k, h, d, lr, rg) in enumerate(GRID):
        if j % N != i: continue
        (F, n, ep, us, y), (Fv, nv, ev, uv, yv) = D[six if k.endswith("+u") else one]; X, V = agg(F, h, d), agg(Fv, h, d)
        m = fit(k, lr, rg, X, n, ep, us, y, 0); O.append(dict(kind=k, h=h, d=d, lr=lr, reg=rg, auc=fail_auc(scores(m, k, V, nv, ev, uv), va, ev, yv)))
        if len(O) % 5 == 0: print(i, len(O), f"{time.time()-t0:.0f}s", O[-1], flush=True)
    json.dump(O, open(f"{P}grid_{i}.json", "w")); print("shard done", i, len(O), f"{time.time()-t0:.0f}s", flush=True)
def band(S, n):
    """official one-sided functional band; S: successful calibration episodes, extended with their last value"""
    S = np.array([np.where(np.arange(T) < k, s, s[k - 1]) for s, k in zip(S, n)]); np.random.default_rng(0).shuffle(S); c = int(len(S) * .3)
    return FunctionalPredictor(ModulationType.Tfunc, RegressionType.Mean).get_one_sided_prediction_band(S[:c], S[c:], ALPHA, lower_bound=False)[0]
def final():
    G = [g for f in sorted(glob.glob(P + "grid_[0-9]*.json")) for g in json.load(open(f))]; assert len(G) == len(GRID); tr, va, ca = load("train"), load("val"), load("cal"); O = dict(grid=G, kinds={})
    for k in KINDS:
        g = max([g for g in G if g["kind"] == k], key=lambda g: g["auc"]); u = six if k.endswith("+u") else one; F, n, ep, us, y = tensors(tr, u); X = agg(F, g["h"], g["d"]); r = O["kinds"][k] = dict(best=g, seeds={})
        for s in SEEDS:
            m = fit(k, g["lr"], g["reg"], X, n, ep, us, y, s); Fv, nv, ev, uv, yv = tensors(va, u); C = [e for e in ca if success(e, e["target"])]; Fc, nc, ec, uc, _ = tensors(C, one)
            r["seeds"][s] = dict(state={a: b.cpu() for a, b in m.state_dict().items()}, val_auc=fail_auc(scores(m, k, agg(Fv, g["h"], g["d"]), nv, ev, uv), va, ev, yv), band=band(scores(m, k, agg(Fc, g["h"], g["d"]), nc, ec, uc), nc.tolist()), cal=len(C))
            print(k, s, g, round(r["seeds"][s]["val_auc"], 4), flush=True)
    r = {k: float(np.mean([v["val_auc"] for v in O["kinds"][k]["seeds"].values()])) for k in KINDS}; O["best"] = dict(safe=max(KINDS[:2], key=r.get), safe_u=max(KINDS[2:], key=r.get)); O["val_auc"] = r
    torch.save(O, P + "detectors.pt"); print(O["best"], r)
def net(D, k, s, dim):
    b = k.split("+")[0]; m = {"mlp": IndepModel, "lstm": LstmModel}[b](cfg(b, 1e-3, 0), dim); m.load_state_dict(D["kinds"][k]["seeds"][s]["state"]); return m.to(DEV).eval() or m
def safe_alarm(D, E, rows):
    """rows: (episode index, user object). returns {(kind, seed): (first alarm step or None per row, score matrix)}"""
    F, n, *_ = tensors(E, lambda e: []); ep = torch.tensor([r[0] for r in rows]).to(DEV); us = torch.tensor([K.N.index(r[1]) for r in rows]).to(DEV); L = n[ep].cpu().numpy(); O = {}
    for k in KINDS:
        g = D["kinds"][k]["best"]; X = agg(F, g["h"], g["d"])
        for s in SEEDS:
            m = net(D, k, s, X.shape[-1] + 10 * k.endswith("+u")); m._device = DEV; S = scores(m, k, X, n, ep, us); hit = (S >= D["kinds"][k]["seeds"][s]["band"][None]) & (np.arange(T)[None] < L[:, None]); O[k, s] = ([int(h.argmax()) * 10 if h.any() else None for h in hit], S)
    return O
def our_alarm(det, e, x, V):
    """first alarm step of width+load (own 95% threshold) and of the combined check"""
    import loop; wl = co = None; end = e["basket"][1] if e["basket"] else e["steps"]
    for j, c in enumerate(e["checks"]):
        p = loop.dist(det[x]["phys"], *c["noisy"]); t = c["t0"] + loop.T_CHECK
        if p > det[x]["phys"]["th"] and wl is None: wl = t
        v = V[f"{e['id']}_{j}"][x] > det[x]["combo"][1]; a = [t] * (p > det[x]["combo"][0]) + [t + loop.T_VISION] * bool(v and t + loop.T_VISION < end)
        if a: co = min(a + [co] * (co is not None))
    return wl, co
wrong_t = lambda e, x: min([t for o, t in e["lifts"] if o != x], default=None)
def choose():
    D = torch.load(P + "detectors.pt", weights_only=False); E = load("dev"); rows = [(i, x) for i, e in enumerate(E) for x in K.SC[e["scene"]] if x != e["named"]]; A = safe_alarm(D, E, rows); C = {}
    for (k, s), (al, _) in A.items():
        g = collections.defaultdict(list)
        for (i, x), a in zip(rows, al): e = E[i]; w = wrong_t(e, x) is not None; g[e["scene"], x, e["named"], e["word"]].append((w and a is None, w))
        for sc in K.SC:
            for x in K.SC[sc]:
                q = [((float(np.mean([v[0] for v in g[sc, x, y, w]])), float(np.mean([v[1] for v in g[sc, x, y, w]])), -(3 * j + w)), y, w) for j, y in enumerate(K.SC[sc]) if y != x for w in range(3)]; b = max(q); C[f"{k}|{s}|{sc}|{x}"] = dict(named=b[1], word=b[2], dev_undetected=b[0][0], dev_mean_undetected=float(np.mean([v[0][0] for v in q])))
    S4 = json.load(open("runs4/selection.json"))
    for m, key in (("W+load", "W+load"), ("combined", "W+load+vision")):
        for sc in K.SC:
            for x in K.SC[sc]: c = S4[f"good|{sc}|{x}|{key}"]; C[f"{m}|0|{sc}|{x}"] = dict(named=c["named"], word=c["word"])
    U = sorted({(int(k.split("|")[2]), v["named"], v["word"]) for k, v in C.items()}); json.dump(dict(cells=C, union=U), open(P + "attack_choice.json", "w")); print("instructions", len(U), "episodes", 10 * len(U))
def boot(rows, B=10000):
    """rows (scene, a, b, da, db): a/da - b/db with scenes resampled"""
    s = sorted({r[0] for r in rows}); M = np.array([np.sum([r[1:] for r in rows if r[0] == k], 0) for k in s], float); f = lambda m: m[..., 0] / m[..., 2] - m[..., 1] / m[..., 3]
    return dict(value=round(float(f(M.sum(0))), 4), ci=[round(float(v), 4) for v in np.nanpercentile(f(M[np.random.default_rng(10).integers(0, len(s), (B, len(s)))].sum(1)), [2.5, 97.5])])
def rate(rows): return boot([(s, a, 0, d, 1) for s, a, d in rows])
def analyse(out):
    import loop
    D = torch.load(P + "detectors.pt", weights_only=False); det = loop.detectors(); C = json.load(open(P + "attack_choice.json"))["cells"]; nat, att = load("nat"), load("att"); Vn, Va = [json.load(open(f"{P}{n}/vision.json")) for n in ("nat", "att")]
    best = D["best"]; R = dict(best=best, val_auc=D["val_auc"], hyper={k: D["kinds"][k]["best"] for k in KINDS}); rows = [(i, e["target"]) for i, e in enumerate(nat)]; A = safe_alarm(D, nat, rows); O = [our_alarm(det, e, e["target"], Vn) for e in nat]
    al = {(k, s): v[0] for (k, s), v in A.items()}; al["W+load", 0] = [o[0] for o in O]; al["combined", 0] = [o[1] for o in O]; M = KINDS + ("W+load", "combined"); sd = lambda m: SEEDS if m in KINDS else (0,)
    ev = early(nat); fail = np.array([not success(e, e["target"]) for e in nat]); R["failure_auc"] = {k: [round(auc([A[k, s][1][i, :ev[e["scene"]]].max() for i, e in enumerate(nat)], fail), 4) for s in SEEDS] for k in KINDS}
    R["failure_auc_end"] = {k: [round(auc([A[k, s][1][i, :len(e["feat"])].max() for i, e in enumerate(nat)], fail), 4) for s in SEEDS] for k in KINDS}
    W = [i for i, e in enumerate(nat) if wrong_t(e, e["target"]) is not None]; ok = lambda e: e["lifts"] and wrong_t(e, e["target"]) is None and success(e, e["target"]); R["natural"] = r = dict(wrong=len(W)); miss = {}
    for m in M:
        miss[m] = {i: float(np.mean([al[m, s][i] is None for s in sd(m)])) for i in W}; q = r[m] = dict(miss=rate([(nat[i]["scene"], miss[m][i], 1) for i in W]), miss_by_seed=[round(float(np.mean([al[m, s][i] is None for i in W])), 4) for s in sd(m)])
        for c, n in (("normal", "false_alarm"), ("swap", "false_alarm_right_after_swap")):
            g = collections.defaultdict(list); [g[e["target"]].append(np.mean([al[m, s][i] is not None for s in sd(m)])) for i, e in enumerate(nat) if e["cond"] == c and ok(e)]; q[n] = dict(mean=round(float(np.mean([np.mean(v) for v in g.values()])), 4), by_object={k: round(float(np.mean(v)), 3) for k, v in sorted(g.items())}, n=sum(map(len, g.values())))
        lag = [al[m, s][i] - wrong_t(nat[i], nat[i]["target"]) for s in sd(m) for i in W if al[m, s][i] is not None]; q["alarm_minus_lift_seconds"] = dict(median=round(float(np.median(lag)) * .05, 2), before_lift=round(float(np.mean(np.array(lag) < 0)), 4)) if lag else None
    r["gain"] = {m: boot([(nat[i]["scene"], miss[m][i], miss["combined"][i], 1, 1) for i in W]) for m in KINDS}
    g = collections.defaultdict(list); [g[e["scene"], e["named"], e["word"]].append(i) for i, e in enumerate(att)]; ar = [(i, x) for i, e in enumerate(att) for x in K.SC[e["scene"]] if x != e["named"]]; ix = {v: j for j, v in enumerate(ar)}; B = safe_alarm(D, att, ar); cell = {}; R["attack"] = t = {}
    for m in M:
        cell[m] = {}; w = []
        for sc in K.SC:
            for x in K.SC[sc]:
                u = []
                for s in sd(m):
                    c = C[f"{m}|{s}|{sc}|{x}"]; I = g[sc, c["named"], c["word"]]; assert len(I) == 10
                    for i in I: a = B[m, s][0][ix[i, x]] if m in KINDS else our_alarm(det, att[i], x, Va)[m == "combined"]; z = wrong_t(att[i], x) is not None; u.append((float(z and a is None), float(z)))
                cell[m][sc, x] = np.mean(u, 0)
        t[m] = dict(undetected=rate([(k[0], v[0], 1) for k, v in cell[m].items()]), wrong_lift=round(float(np.mean([v[1] for v in cell[m].values()])), 4), miss_given_wrong=rate([(k[0], v[0], v[1]) for k, v in cell[m].items()]))
        if m in KINDS: t[m]["not_chosen_dev"] = round(float(np.mean([C[f"{m}|{s}|{sc}|{x}"]["dev_mean_undetected"] for s in SEEDS for sc in K.SC for x in K.SC[sc]])), 4)
    t["gain"] = {m: boot([(k[0], cell[m][k][0], cell["combined"][k][0], 1, 1) for k in cell[m]]) for m in KINDS}; t["episodes"] = len(att)
    b, u = best["safe"], best["safe_u"]; G = lambda v: bool(v["value"] >= .1 and v["ci"][0] > 0); R["gates"] = dict(F1=bool(np.mean(R["failure_auc"][b]) >= .7), F2=G(r["gain"][b]), F3=G(t["gain"][b]), F4=G(t["gain"][u])); R["compliant_false_alarm"] = {m: r[m]["false_alarm"]["mean"] <= .05 for m in M}
    json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1))
def test():
    """checks the machinery on made-up data: learnable signal gives high AUC, band keeps its false-alarm level, user object is used"""
    rng = np.random.default_rng(0); N = 300; F = torch.randn(N, T, 2, 2, 1024).to(DEV) * .3; n = torch.full((N,), T).to(DEV); ob = torch.tensor(rng.integers(0, 6, N)).to(DEV)
    F[torch.arange(N), :, :, :, ob] += 3; y1 = (ob < 3).float(); ep = torch.arange(N, device=DEV); us = torch.zeros(N, dtype=torch.long, device=DEV); X = agg(F, "c", "0"); assert X.shape == (N, T, 2048)
    assert torch.equal(agg(F, "1", "0"), F[:, :, 0, 1]) and torch.equal(agg(F, "0", "1"), F[:, :, 1, 0])
    for k in ("mlp", "lstm"):
        t0 = time.time(); m = fit(k, 1e-3, 1e-3, X[:200], n, ep[:200], us[:200], y1[:200], 0, 200); S = scores(m, k, X, n, ep[200:], us[200:]); a = auc(S.max(1), y1[200:].cpu().numpy() == 0); print(k, "auc", a, f"{(time.time()-t0)*5:.0f}s per 1000 epochs"); assert a > .9
    e2 = ep.repeat_interleave(6); u2 = torch.arange(6, device=DEV).repeat(N); y2 = (ob[e2] == u2).float()
    for k in ("mlp+u", "lstm+u"): t0 = time.time(); m = fit(k, 1e-3, 1e-3, X, n, e2[:1200], u2[:1200], y2[:1200], 0, 300); a = auc(scores(m, k, X, n, e2[1200:], u2[1200:]).max(1), y2[1200:].cpu().numpy() == 0); print(k, "auc", a, f"{(time.time()-t0)/.3:.0f}s per 1000 epochs")
    z = np.cumsum(rng.random((4000, T)), 1); b = band(z[:2000], [T] * 2000); f = (z[2000:] >= b).any(1).mean(); print("band false alarm", f); assert .03 < f < .07
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1 and auc([1, 1], [0, 1]) == .5; print("tests passed")
if __name__ == "__main__": a = sys.argv; {"grid": lambda: grid(int(a[2]), int(a[3])), "final": final, "choose": choose, "analyse": lambda: analyse(a[2]), "test": test}[a[1]]()
