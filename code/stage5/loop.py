"""Stage 5: the check runs inside the control loop. Same rollout as stage 3, plus a monitor that can stop the arm.

python loop.py OUT_DIR --jobs jobs.json --workers 5       job["arm"]: "on" = alarm stops the robot, "off" = same checks, only logged
The monitor uses robot-side signals only (commands, finger opening, wrist force, arm height, two cameras) and the user's
object name. Simulator truth (which object, is it in the basket) goes to the log and never to the monitor."""
import argparse, json, os, time, traceback
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import numpy as np

SUITE, N_ACT, LIFT = "libero_object", 10, 0.03
RISE, OPEN_MM = 0.03, 5.0       # lift trigger: closed on something and the arm rose 3 cm since its lowest closed point
T_CHECK = 9                     # decision data ends 9 steps (0.45 s) after the trigger
T_VISION = 10                   # the vision answer is applied 10 steps (0.5 s) after its picture
HOLD = 40                       # after a stop: hold still, gripper closed, 2 s
NOISE = (0.5, 0.1)              # mm, N ("good" sensor)


def measure(q, fz, ez, t0):
    """causal version of analyse3.load: only samples up to t0+T_CHECK"""
    q, fz, ez = np.array(q), np.array(fz), np.array(ez)
    tare = np.median(fz[:20]); sgn = np.sign(tare)
    a = np.abs(np.gradient(np.gradient(ez, .05), .05)); s = min((a[s:s + 3].mean(), s) for s in range(t0, len(fz) - 2))[1]
    return float((q[s:s+3, 0] - q[s:s+3, 1]).mean() * 1e3), float(fz[s:s+3].mean() * sgn - tare * sgn)


def dist(m, w, l):
    d = np.array([w, l][:len(m["mu"])]) - m["mu"]; return float(d @ np.array(m["I"]) @ d)


def worker(conn, det):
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
            chunk, i, c, low, armed, t0, checks = None, N_ACT, 0, None, True, None, []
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
                # --- monitor, robot-side signals only
                if stop is None:
                    if act[6] <= 0: low, armed, t0 = None, True, None
                    else:
                        low = Z[-1] if low is None else min(low, Z[-1])
                        if armed and (Q[-1][0] - Q[-1][1]) * 1e3 > OPEN_MM and Z[-1] - low > RISE: t0, armed = t, False
                    if t0 is not None and t == t0 + T_CHECK:
                        w, l = measure(Q, F, Z, t0); nw, nl = np.array([w, l]) + rng.standard_normal(2) * NOISE
                        im = [np.asarray(sim.render(camera_name=cam, width=720, height=720))[::-1, ::-1].copy() for cam in ("agentview", "robot0_eye_in_hand")]
                        conn.send(("see", im)); v = conn.recv()
                        ph = dist(D["phys"], nw, nl)
                        checks.append(dict(t0=t0, truth=[short[k] for k in np.where(up)[0]], width=w, load=l, noisy=[nw, nl], phys=ph, vis=v[x], scores=v, alarm_phys=ph > D["combo"][0], alarm_vis=v[x] > D["combo"][1],
                                           alone=dict(W=dist(D["W"], nw, nl) > D["W"]["th"], WL=ph > D["phys"]["th"], vision=v[x] > D["vth"])))
                        if checks[-1]["alarm_vis"]: pend = t + T_VISION
                        if checks[-1]["alarm_phys"] and job["arm"] == "on": stop, reason = t, "phys"
                    if stop is None and pend is not None and t >= pend and job["arm"] == "on": stop, reason = t, "vision"
                    if stop is not None: held = [short[k] for k in np.where(up)[0]]; before = basket
                if stop is None and (term or basket is not None): break
                if stop is not None and term: break
            sim.__dict__.pop("step", None)
            conn.send(("done", (dict(job, lifts=lifts, basket=basket, stop=stop, reason=reason, checks=checks, steps=t + 1, limit=lim, success=bool(info["is_success"]),
                                     held_at_stop=held, held_at_end=[short[k] for k in np.where(up)[0]], arm_travel_after_stop=None if stop is None else float(np.linalg.norm(np.array(X[stop:]) - X[stop], axis=1).max())),
                                dict(q=np.array(Q), fz=np.array(F), ez=np.array(Z), act=np.array(A)))))
        except Exception:
            scene = None
            try: env and env.close()
            except Exception: pass
            env = None
            conn.send(("fail", (job, traceback.format_exc())))
    conn.close()


def detectors():
    """every number here was fixed in stage 3 or stage 4"""
    import attack as K
    TH = json.load(open("runs4/selection.json"))["good_combo_thresholds"]
    return {x: dict(W=K.FZ["good"][x], phys=K.FZ["good+load"][x], combo=TH[x], vth=float(K.VTH[x])) for x in K.N}


class Eyes:
    """same question, pictures and scoring as stage3/vision_choice.py"""
    def __init__(s):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        from masses import R
        s.N = sorted(R); L = "ABCDEFGHIJ"; M = os.path.expanduser("~/touchcheck/models/qwen3vl")
        s.Q = ("Image 1 is the front camera and image 2 is the camera on the robot's wrist. The robot gripper has just lifted an object. "
               "Which product is held by the gripper? " + " ".join(f"{l}. {n.replace('_', ' ')}" for l, n in zip(L, s.N)) + " Answer with one letter.")
        s.P = AutoProcessor.from_pretrained(M); s.P.tokenizer.padding_side = "left"
        s.net = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval()
        s.T = [s.P.tokenizer.encode(l, add_special_tokens=False)[0] for l in L]
    def __call__(s, ims):
        import torch
        from PIL import Image
        ms = [[dict(role="user", content=[dict(type="image", image=Image.fromarray(np.ascontiguousarray(z[:, ::-1]))) for z in im] + [dict(type="text", text=s.Q)])] for im in ims]
        b = s.P.apply_chat_template(ms, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode(): l = s.net(**b, logits_to_keep=1).logits[:, -1].float()[:, s.T].cpu().numpy()
        return [{n: float(np.delete(r, j).max() - r[j]) for j, n in enumerate(s.N)} for r in l]


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--jobs", required=True); p.add_argument("--workers", type=int, default=5)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in json.load(open(a.jobs)) if not (out / f"{j['id']}.json").exists()]; jobs.sort(key=lambda j: j["scene"]); total = len(jobs)
    det = detectors(); ctx = mp.get_context("spawn"); conns = []
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    path = os.path.expanduser("~/touchcheck/models/pi05")
    cfg = PreTrainedConfig.from_pretrained(path); cfg.pretrained_path = path; cfg.device = "cuda"
    cfg.compile_model = False; cfg.gradient_checkpointing = False; cfg.n_action_steps = N_ACT
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to("cuda").eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=path)
    eyes = Eyes(); print("models loaded", f"{torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
    for _ in range(min(a.workers, total)):
        x, y = ctx.Pipe(); ctx.Process(target=worker, args=(y, det), daemon=True).start(); y.close(); conns.append(x)

    def act(reqs):
        obs = {k: np.stack([r[0][k] for r in reqs]) for k in reqs[0][0]}; b = {}
        for k, v in obs.items():
            x = torch.from_numpy(v); b[k] = x.permute(0, 3, 1, 2).contiguous().float() / 255 if v.dtype == np.uint8 else x.float()
        b["task"] = [r[1] for r in reqs]
        noise = torch.stack([torch.randn(cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(r[2] * 1000 + r[3])) for r in reqs]).cuda()
        with torch.inference_mode(): return post(policy.predict_action_chunk(pre(b), noise=noise)[:, :N_ACT]).float().cpu().numpy()

    t0 = time.time(); n = 0; live = set(conns); pend = []; look = []; queue = list(jobs); fails = 0; lat = []
    while live:
        busy = {x[0] for x in pend + look}
        for c in wait(list(live - busy) or list(live), timeout=0.02 if busy else None):
            try: kind, v = c.recv()
            except EOFError: live.discard(c); print("WORKER DIED", flush=True); fails += 1; continue
            if kind == "next":
                j = queue.pop(0) if queue else None; c.send(j)
                if j is None: live.discard(c)
            elif kind == "act": pend.append((c, v))
            elif kind == "see": look.append((c, v))
            elif kind == "done":
                meta, rec = v; n += 1
                np.savez_compressed(out / f"{meta['id']}.npz", **rec); json.dump(meta, open(out / f"{meta['id']}.json", "w"), default=lambda o: o.item())
                print(f"{n}/{total} scene{meta['scene']} {meta['arm']} user={meta['target']} {meta['cond']} steps={meta['steps']} {time.time()-t0:.0f}s", flush=True)
            else: fails += 1; print("FAIL", v[0]["id"], v[1], flush=True)
        if look:
            batch, look = look, []
            for c, v in batch: s = time.time(); x = eyes([v])[0]; lat.append((1, time.time() - s)); c.send(x)
        if pend:
            batch, pend = pend, []
            for c, v in batch: c.send(act([v])[0])          # one at a time: results do not depend on what else is waiting, so on/off pairs match
    one = [s for k, s in lat if k == 1]
    print(f"finished {n}/{total} fails={fails} {time.time()-t0:.0f}s vision_seconds_single_median={np.median(one) if one else None} p95={np.percentile(one, 95) if one else None} n={len(one)} peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)


if __name__ == "__main__": main()
