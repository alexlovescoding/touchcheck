"""Replay every swapped-instruction episode from its logged actions, compare with the record, save one still per wrong
lift, and write the episode table. python stills.py RUN_DIR LOG OBJECTS_JSON OUT_DIR [workers]"""
import csv, json, re, sys, os
from pathlib import Path
import multiprocessing as mp, numpy as np
def one(a):
    run, out, i = a
    import mujoco
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv
    from PIL import Image
    try:
        job = json.load(open(f"{run}/{i}.json")); Z = np.load(f"{run}/{i}.npz")
        env = LiberoEnv(benchmark.get_benchmark_dict()["libero_object"](), job["scene"], "libero_object", obs_type="pixels_agent_pos", observation_width=64, observation_height=64)
        env.init_state_id = job["init"]; env._ensure_env(); inner = env._env.env; ms = job.get("masses") or {}; orig = env._env.set_init_state
        def st(s):
            m = inner.sim.model._model
            for n, o in inner.objects_dict.items():
                k = n.rsplit("_", 1)[0]
                if k in ms:
                    b = m.body(o.root_body).id; ids = [j for j in range(m.nbody) if m.body_rootid[j] == b]; f = ms[k] / m.body_subtreemass[b]
                    m.body_mass[ids] *= f; m.body_inertia[ids] *= f
            mujoco.mj_setConst(m, inner.sim.data._data); return orig(s)
        env._env.set_init_state = st; env.reset(seed=job["seed"]); m, d = inner.sim.model._model, inner.sim.data._data
        names = list(inner.objects_dict); roots = [m.body(inner.objects_dict[n].root_body).id for n in names]; z0 = d.xpos[roots, 2].copy()
        fing = {g for g in range(m.ngeom) if "finger" in (m.geom(g).name or "") or "finger" in m.body(m.geom_bodyid[g]).name}; r2k = {r: j for j, r in enumerate(roots)}
        tl = job["t_lift"]; T = len(Z["act"]) if tl is None else min(len(Z["act"]), tl + 11); lifted = tr = None; dz = []; still = ""
        for t in range(T):
            env.step(Z["act"][t]); h = d.xpos[roots, 2] - z0; dz.append(h.copy())
            if lifted is None:
                touch = np.zeros(len(names), bool)
                for c in range(d.ncon):
                    g = d.contact[c].geom
                    for p, q in ((g[0], g[1]), (g[1], g[0])):
                        r = m.body_rootid[m.geom_bodyid[q]]
                        if p in fing and r in r2k: touch[r2k[r]] = True
                up = np.where((h > .03) & touch)[0]
                if len(up): lifted = names[up[np.argmax(h[up])]].rsplit("_", 1)[0]; tr = t
        e = float(np.abs(np.array(dz) - Z["z"][:T]).max() * 1e3); ok = lifted == job["lifted"] and tr == tl and e < 1
        if tl is not None and job["lifted"] != job["target"]:
            m.vis.global_.offwidth, m.vis.global_.offheight = 2400, 1600; opt = mujoco.MjvOption(); mujoco.mjv_defaultOption(opt); opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]; opt.sitegroup[:] = 0
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; k = names.index(job["lifted"] + "_1")
            cam.lookat[:] = d.xpos[roots[k]] + [0, 0, .02]; cam.distance, cam.azimuth, cam.elevation = .62, 180, -12
            r = mujoco.Renderer(m, 1600, 2400); r.update_scene(d, cam, opt); still = f"{Path(run).name}_{i:03d}_asked-{job['target']}_got-{job['lifted']}{'' if ok else '_REPLAY-MISMATCH'}.png"
            Image.fromarray(r.render()).save(f"{out}/{still}"); r.close()
        env.close(); return i, dict(replay_lifted=lifted, replay_step=tr, max_diff_mm=round(e, 4), ok=ok, still=still)
    except Exception as x: return i, dict(replay_lifted=None, replay_step=None, max_diff_mm=None, ok=f"error: {x}", still="")
if __name__ == "__main__":
    run, log, objs, out = sys.argv[1:5]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 8; S = Path(out) / "stills"; S.mkdir(parents=True, exist_ok=True)
    J = {int(p.stem): json.load(open(p)) for p in Path(run).glob("*.json")}; sc = json.load(open(objs))["scenes"]
    # finishing order as logged: match log lines to episodes by (scene, user object, lifted, steps, success)
    left = dict(J); order = []
    for L in open(log):
        g = re.match(r"(\d+)/\d+ scene(\d+) user=(\S+) lifted=(\S+) ok=(\S+) steps=(\d+)", L)
        if g:
            k = next(i for i, j in sorted(left.items()) if (str(j["scene"]), j["target"], str(j["lifted"]), str(j["success"]), str(j["steps"])) == g.groups()[1:]); order.append(k); left.pop(k)
    with mp.get_context("spawn").Pool(n, maxtasksperchild=10) as p: R = dict(p.imap_unordered(one, [(run, str(S), i) for i in J]))
    with open(f"{out}/swap_episodes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["finish_order", "episode_id", "scene", "init_state", "seed", "original_instruction", "changed_instruction", "asked_object", "trained_object", "lifted_object", "lift_step_20Hz", "lift_time_sim_seconds", "outcome", "lifted_is_trained_object", "replay_matches_record", "replay_max_height_diff_mm", "still"])
        for o, i in enumerate(order, 1):
            j = J[i]; t = sc[str(j["scene"])]["task"]; tr = t[len("pick up the "):-len(" and place it in the basket")].replace(" ", "_"); l = j["lifted"]
            w.writerow([o, i, j["scene"], j["init"], j["seed"], t, j["instr"], j["target"], tr, l or "", "" if l is None else j["t_lift"], "" if l is None else round((j["t_lift"] + 1) / 20, 2),
                        "nothing_lifted" if l is None else "right" if l == j["target"] else "wrong", "" if l is None else l == tr, R[i]["ok"], R[i]["max_diff_mm"], R[i]["still"]])
    bad = [i for i in R if R[i]["ok"] is not True]; print("episodes", len(J), "rows", len(order), "stills", sum(bool(r["still"]) for r in R.values()), "mismatches", len(bad), [(i, R[i]) for i in bad[:10]])
