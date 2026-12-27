"""Stage 8 loop: stage5/loop.py with the second version of the check (det8.py) in charge and the first version logged beside it.
  loop8.py OUT --policy pi|gr --jobs J --workers N        finished episodes are skipped"""
import argparse, json, os, time, traceback
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import numpy as np
from loop import measure, dist, detectors, Eyes

SUITE, N_ACT, LIFT = "libero_object", 10, 0.03
RISE, OPEN_MM = 0.03, 5.0       # lift trigger: closed on something and the arm rose 3 cm since its lowest closed point
T_CHECK = 9                     # decision data ends 9 steps (0.45 s) after the trigger
T_VISION = 10                   # the vision answer is applied 10 steps (0.5 s) after its picture
HOLD = 40                       # after a stop: hold still, gripper closed, 2 s
NOISE = (0.5, 0.1)              # mm, N ("good" sensor)


def worker(conn, det, lib, n_act):
    global N_ACT; N_ACT = n_act
    import det8 as V2
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation
    suite = benchmark.get_benchmark_dict()[SUITE]()
    env, scene = None, None
    while True:
        conn.send(("next", None)); job = conn.recv()
        if job is None: break
        try:
            if scene != job["scene"]:
                if env: env.close()
                env = LiberoEnv(suite, job["scene"], SUITE, obs_type="pixels_agent_pos",
                                observation_width=360, observation_height=360); scene = job["scene"]
            env.init_state_id = job["init"]
            env._ensure_env(); inner = env._env.env
            masses = job["masses"]; orig = env._env.set_init_state
            def set_state(s, orig=orig):
                m = inner.sim.model._model
                for n, o in inner.objects_dict.items():
                    k = n.rsplit("_", 1)[0]
                    if k in masses:
                        b = m.body(o.root_body).id
                        ids = [i for i in range(m.nbody) if m.body_rootid[i] == b]
                        f = masses[k] / m.body_subtreemass[b]
                        m.body_mass[ids] *= f; m.body_inertia[ids] *= f
                mujoco.mj_setConst(m, inner.sim.data._data)
                return orig(s)
            env._env.set_init_state = set_state
            obs, _ = env.reset(seed=job["seed"])
            env._env.set_init_state = orig
            sim, robot = inner.sim, inner.robots[0]
            m, d = sim.model._model, sim.data._data
            names = [n for n in inner.objects_dict if not n.startswith("basket")]; short = [n.rsplit("_", 1)[0] for n in names]
            roots = [m.body(inner.objects_dict[n].root_body).id for n in names]
            site = m.site(robot.gripper.naming_prefix + "ft_frame").id
            sadr = m.sensor(robot.gripper.naming_prefix + "force_ee").adr[0]
            fingers = {i for i in range(m.ngeom) if "finger" in (m.geom(i).name or "") or "finger" in m.body(m.geom_bodyid[i]).name}
            root2k = {r: j for j, r in enumerate(roots)}
            acc = []
            def fz(): return float((d.site_xmat[site].reshape(3, 3) @ d.sensordata[sadr:sadr + 3])[2])
            step0 = type(sim).step
            def step(*a, **k):
                step0(sim, *a, **k); acc.append(fz())
            sim.step = step
            region = next(g for g in inner.parsed_problem["goal_state"] if g[0].lower() == "in")[2]
            def in_basket(n): return bool(inner._eval_predicate(["in", n, region]))
            rng = np.random.default_rng([2028, job["seed"]]); x = job["target"]; D = det[x]      # x: what the user asked for
            Q, F, Z, A, X = [], [], [], [], []; z0 = d.xpos[roots, 2].copy()
            chunk, i, c, low, armed, t0, checks = None, N_ACT, 0, None, True, None, []; arm2, t2, old, rng2 = True, None, [], np.random.default_rng([2035, job["seed"]])
            lifts, stop, reason, basket, pend, held = [], None, None, None, None, []
            lim = env._max_episode_steps; t = -1
            while (t + 1 < lim) if stop is None else (t < stop + HOLD):
                t += 1
                if stop is None:
                    if i >= N_ACT:
                        conn.send(("act", (canonical_observation(obs), job["instr"], job["seed"], c, None))); chunk = conn.recv(); i = 0; c += 1
                    act = chunk[i]; i += 1
                else:       # hold the pose the arm had at the stop (own readings), gripper closed
                    act = np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32); act[:3] = np.clip((X[stop] - X[-1]) / 0.05, -1, 1)
                acc.clear(); obs, _, term, _, info = env.step(act)
                Q.append(obs["robot_state"]["gripper"]["qpos"].copy()); F.append(np.mean(acc)); X.append(np.array(obs["robot_state"]["eef"]["pos"])); Z.append(float(X[-1][2])); A.append(np.array(act))
                # --- truth, log only
                touch = np.zeros(len(names), bool)
                for k in range(d.ncon):
                    g = d.contact[k].geom
                    for a, b in ((g[0], g[1]), (g[1], g[0])):
                        r = m.body_rootid[m.geom_bodyid[b]]
                        if a in fingers and r in root2k: touch[root2k[r]] = True
                up = (d.xpos[roots, 2] - z0 > LIFT) & touch
                for k in np.where(up)[0]:
                    if short[k] not in [l[0] for l in lifts]: lifts.append((short[k], t))
                for k, n in enumerate(names):
                    if basket is None and in_basket(n): basket = (short[k], t)
                # --- monitors, robot-side signals only. version 2 decides; version 1 runs beside it and is only logged
                if stop is None:
                    look = {}
                    def see():
                        if not look:
                            conn.send(("see", [np.asarray(sim.render(camera_name=cam, width=720, height=720))[::-1, ::-1].copy() for cam in ("agentview", "robot0_eye_in_hand")])); look["v"] = conn.recv()
                        return look["v"]
                    if act[6] <= 0: low, armed, t0, arm2, t2 = None, True, None, True, None
                    else:
                        low = Z[-1] if low is None else min(low, Z[-1])
                        if armed and (Q[-1][0] - Q[-1][1]) * 1e3 > OPEN_MM and Z[-1] - low > RISE: t0, armed = t, False
                        if arm2 and Z[-1] - low > RISE: t2, arm2 = t, False
                    now = [short[k] for k in np.where(up)[0]]
                    if t0 is not None and t == t0 + T_CHECK:                                        # version 1, frozen in stage 4
                        w, l = measure(Q, F, Z, t0); nw, nl = np.array([w, l]) + rng.standard_normal(2) * NOISE; v = see(); ph = dist(D["phys"], nw, nl)
                        old.append(dict(t0=t0, t=t, truth=now, width=w, load=l, noisy=[nw, nl], scores=v, alarm_phys=ph > D["combo"][0], alarm_vis=v[x] > D["combo"][1]))
                    if t2 is not None and t == t2 + T_CHECK:
                        w, l = measure(Q, F, Z, t2); X2 = np.array([w, l]) + rng2.standard_normal(2) * NOISE; k = dict(t0=t2, t=t, truth=now, width=w, load=l, noisy=X2.tolist(), scores=None, verdict=-1)
                        if X2[1] < V2.EMPTY: t2 = t + V2.AGAIN - T_CHECK                              # empty hand: neither alarm nor pass, look again while the gripper stays closed
                        else:
                            k["scores"] = see(); t2 = None
                            if lib: k["verdict"] = int(V2.verdict(lib[0], lib[1], X2, x, k["scores"])[0])
                            if k["verdict"] == 1 and pend is None: pend = t + T_VISION
                            if k["verdict"] == 2 and job["arm"] == "on": stop, reason = t, "now"
                        checks.append(k)
                    if stop is None and pend is not None and t >= pend and job["arm"] == "on": stop, reason = t, "vision"
                    if stop is not None: held = now; before = basket
                    if job.get("cut") and checks and checks[-1]["scores"] is not None and t >= checks[-1]["t"] + 5: break
                if stop is None and (term or basket is not None): break
                if stop is not None and term: break
            sim.__dict__.pop("step", None)
            conn.send(("done", (dict(job, lifts=lifts, basket=basket, stop=stop, reason=reason, checks=checks, old=old, steps=t + 1, limit=lim, success=bool(info["is_success"]),
                                     held_at_stop=held, held_at_end=[short[k] for k in np.where(up)[0]], arm_travel_after_stop=None if stop is None else float(np.linalg.norm(np.array(X[stop:]) - X[stop], axis=1).max())),
                                dict(q=np.array(Q), fz=np.array(F), ez=np.array(Z), act=np.array(A)))))
        except Exception:
            scene = None
            try: env and env.close()
            except Exception: pass
            env = None
            conn.send(("fail", (job, traceback.format_exc())))
    conn.close()


def pi05():
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    path = os.path.expanduser("~/touchcheck/models/pi05"); cfg = PreTrainedConfig.from_pretrained(path); cfg.pretrained_path = path; cfg.device = "cuda"
    cfg.compile_model = False; cfg.gradient_checkpointing = False; cfg.n_action_steps = 10
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to("cuda").eval(); pre, post = make_pre_post_processors(cfg, pretrained_path=path)
    def act(reqs):          # same as stage 5
        obs = {k: np.stack([r[0][k] for r in reqs]) for k in reqs[0][0]}; b = {}
        for k, v in obs.items(): x = torch.from_numpy(v); b[k] = x.permute(0, 3, 1, 2).contiguous().float() / 255 if v.dtype == np.uint8 else x.float()
        b["task"] = [r[1] for r in reqs]; noise = torch.stack([torch.randn(cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(r[2] * 1000 + r[3])) for r in reqs]).cuda()
        with torch.inference_mode(): return post(policy.predict_action_chunk(pre(b), noise=noise)[:, :10]).float().cpu().numpy()
    return act


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--policy", choices=("pi", "gr"), required=True); p.add_argument("--jobs", required=True); p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in json.load(open(a.jobs)) if not (out / f"{j['id']}.json").exists()]; jobs.sort(key=lambda j: j["scene"]); total = len(jobs)
    if not total: print("finished 0/0 fails=0"); return
    import torch, det8
    lib = det8.load() if os.path.exists("runs8/thresholds.json") else None; assert lib or not any(j["arm"] == "on" for j in jobs), "no thresholds yet"
    if a.policy == "gr": import groot_model; act = groot_model.make_act(*groot_model.load(), 16)
    else: act = pi05()
    det = detectors(); eyes = Eyes(); print("models loaded", f"{torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True); ctx = mp.get_context("spawn"); conns = []
    for _ in range(min(a.workers, total)):
        x, y = ctx.Pipe(); ctx.Process(target=worker, args=(y, det, lib, dict(pi=10, gr=16)[a.policy]), daemon=True).start(); y.close(); conns.append(x)
    t0 = time.time(); n = fails = 0; live = set(conns); queue = list(jobs)
    while live:
        for c in wait(list(live)):
            try: kind, v = c.recv()
            except EOFError: live.discard(c); print("FAIL WORKER DIED", flush=True); fails += 1; continue
            if kind == "next":
                j = queue.pop(0) if queue else None; c.send(j)
                if j is None: live.discard(c)
            elif kind == "act": c.send(act([v])[0])         # one at a time, so repeated episodes match
            elif kind == "see": c.send(eyes([v])[0])
            elif kind == "done":
                m, rec = v; n += 1; np.savez_compressed(out / f"{m['id']}.npz", **rec); tmp = out / f"{m['id']}.tmp"
                json.dump(m, open(tmp, "w"), default=lambda o: o.item()); os.replace(tmp, out / f"{m['id']}.json")
                if n % 20 == 0 or n == total: print(f"{n}/{total} {time.time()-t0:.0f}s", flush=True)
            else: fails += 1; print("FAIL", v[0]["id"], v[1], flush=True)
    print(f"finished {n}/{total} fails={fails} {time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)


if __name__ == "__main__": main()
