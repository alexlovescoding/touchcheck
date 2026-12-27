"""Batched pi0.5 rollouts in LIBERO with full physical logging.

python rollout.py OUT_DIR --jobs jobs.json --workers 10
jobs.json: list of {scene, instr, target, init, seed, cfg, masses}
  scene   task id whose layout is used      instr   sentence given to the policy
  target  object named in the USER's original instruction (what the monitor sees)
Workers step the simulator and ask for an action chunk when theirs runs out; the main
process batches whatever requests are waiting. Policy noise is seeded per episode and chunk."""
import argparse, json, os, time, traceback
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import numpy as np

SUITE, N_ACT, LIFT = "libero_object", 10, 0.03


def worker(conn):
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
            # LIBERO rebuilds the model on every hard reset, so masses are set right after it, before settling.
            masses = job.get("masses") or {}
            orig = env._env.set_init_state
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
            names = list(inner.objects_dict); roots = [m.body(inner.objects_dict[n].root_body).id for n in names]
            site = m.site(robot.gripper.naming_prefix + "ft_frame").id
            sadr = m.sensor(robot.gripper.naming_prefix + "force_ee").adr[0]
            gbody = m.site_bodyid[site]
            grip = m.body_subtreemass[gbody]
            fingers = {i for i in range(m.ngeom) if "finger" in (m.geom(i).name or "") or "finger" in m.body(m.geom_bodyid[i]).name}
            root2k = {r: j for j, r in enumerate(roots)}
            acc = []
            def fz(): return float((d.site_xmat[site].reshape(3, 3) @ d.sensordata[sadr:sadr + 3])[2])
            step0 = type(sim).step
            def step(*a, **k):
                step0(sim, *a, **k); acc.append(fz())
            sim.step = step
            log = {k: [] for k in ("z", "xy", "fz", "eef", "q", "touch", "act")}
            z0 = d.xpos[roots, 2].copy(); img = None; lifted = None; success = False; tl = None; frames = {}
            chunk, i, c = None, N_ACT, 0
            for t in range(env._max_episode_steps):
                if i >= N_ACT:
                    conn.send(("act", (canonical_observation(obs), job["instr"], job["seed"], c, {n: d.xpos[r].copy() for n, r in zip(names, roots)} if job.get("scripted") else None)))
                    chunk = conn.recv(); i = 0; c += 1
                acc.clear(); obs, _, term, _, info = env.step(chunk[i]); i += 1
                touch = np.zeros(len(names), bool)
                for q in range(d.ncon):
                    g = d.contact[q].geom
                    for a, b in ((g[0], g[1]), (g[1], g[0])):
                        if a in fingers and m.body_rootid[m.geom_bodyid[b]] in root2k: touch[root2k[m.body_rootid[m.geom_bodyid[b]]]] = True
                dz = d.xpos[roots, 2] - z0
                log["z"].append(dz.copy()); log["xy"].append(d.xpos[roots, :2].copy()); log["fz"].append(np.mean(acc))
                log["eef"].append(obs["robot_state"]["eef"]["pos"].copy()); log["q"].append(obs["robot_state"]["gripper"]["qpos"].copy())
                log["touch"].append(touch); log["act"].append(chunk[i - 1].copy())
                up = np.where((dz > LIFT) & touch)[0]
                if lifted is None and len(up):
                    lifted = names[up[np.argmax(dz[up])]].rsplit("_", 1)[0]; tl = t
                if tl is not None and t in (tl, tl + 5, tl + 9):
                    for cn, cam in (("main", "agentview"), ("wrist", "robot0_eye_in_hand")):   # 720 px, for the vision check only
                        frames[f"{cn}{t - tl}"] = np.asarray(sim.render(camera_name=cam, width=720, height=720))[::-1, ::-1].copy()
                if job.get("video") and t % 2 == 0: frames[f"v{t:03d}"] = obs["pixels"]["image"][::-1, ::-1].copy()
                success |= bool(info["is_success"])
                if term or (job.get("stop_after_lift") and tl is not None and t >= tl + 12): break
            sim.__dict__.pop("step", None)
            rec = {k: np.array(v) for k, v in log.items()}
            meta = dict(job, lifted=lifted, t_lift=tl, success=success, steps=t + 1, grip_mass=float(grip), names=names,
                        true_mass={n.rsplit("_", 1)[0]: float(m.body_subtreemass[r]) for n, r in zip(names, roots)})
            conn.send(("done", (meta, rec, frames)))
        except Exception:
            scene = None
            try: env and env.close()
            except Exception: pass
            env = None
            conn.send(("fail", (job, traceback.format_exc())))
    conn.close()


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--jobs", required=True)
    p.add_argument("--workers", type=int, default=10); p.add_argument("--policy", default=os.path.expanduser("~/touchcheck/models/pi05"))
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(j, id=j.get("id", k)) for k, j in enumerate(json.load(open(a.jobs)))]
    jobs = [j for j in jobs if not (out / f"{j['id']}.json").exists()]
    jobs.sort(key=lambda j: j["scene"]); total = len(jobs)          # same scene back to back
    ctx = mp.get_context("spawn"); conns = []; procs = []
    for _ in range(min(a.workers, total)):
        x, y = ctx.Pipe(); q = ctx.Process(target=worker, args=(y,), daemon=True); q.start(); y.close(); conns.append(x); procs.append(q)
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(a.policy); cfg.pretrained_path = a.policy; cfg.device = "cuda"
    cfg.compile_model = False; cfg.gradient_checkpointing = False; cfg.n_action_steps = N_ACT
    policy = get_policy_class(cfg.type).from_pretrained(a.policy, config=cfg).to("cuda").eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.policy)
    print("policy loaded", flush=True)

    def act(reqs):
        obs = {k: np.stack([r[0][k] for r in reqs]) for k in reqs[0][0]}
        b = {}
        for k, v in obs.items():
            x = torch.from_numpy(v); b[k] = x.permute(0, 3, 1, 2).contiguous().float() / 255 if v.dtype == np.uint8 else x.float()
        b["task"] = [r[1] for r in reqs]
        noise = torch.stack([torch.randn(cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(r[2] * 1000 + r[3])) for r in reqs]).cuda()
        with torch.inference_mode():
            ch = policy.predict_action_chunk(pre(b), noise=noise)[:, :N_ACT]
            return post(ch).float().cpu().numpy()

    t0 = time.time(); n = 0; ok = 0; live = set(conns); pend = []; queue = list(jobs); fails = 0
    while live:
        for c in wait(list(live - {x[0] for x in pend}) or list(live), timeout=0.02 if pend else None):
            try: kind, v = c.recv()
            except EOFError:
                live.discard(c); print("WORKER DIED", flush=True); fails += 1; continue
            if kind == "next":
                j = queue.pop(0) if queue else None; c.send(j)
                if j is None: live.discard(c)      # normal exit
            elif kind == "act": pend.append((c, v))
            elif kind == "done":
                meta, rec, fr = v; n += 1; ok += meta["success"]
                np.savez_compressed(out / f"{meta['id']}.npz", **rec, **{"img_" + k: x for k, x in fr.items()})
                json.dump(meta, open(out / f"{meta['id']}.json", "w"))
                print(f"{n}/{total} scene{meta['scene']} user={meta['target']} lifted={meta['lifted']} ok={meta['success']} steps={meta['steps']} {time.time()-t0:.0f}s", flush=True)
            else: fails += 1; print("FAIL", v[0]["id"], v[1], flush=True)
        if pend:
            batch, pend = pend, []
            for (c, _), x in zip(batch, act([v for _, v in batch])): c.send(x)
    print(f"finished {n}/{total} success={ok} fails={fails} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__": main()
