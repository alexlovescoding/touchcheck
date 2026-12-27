"""Replay recorded episodes from their logged actions, check they match the record, and render raw clips.
python replay.py RUN_DIR OUT_DIR ID[:stop_step] ...
No policy is involved, so the extra camera cannot affect what the model saw. With :stop_step the logged actions end
there and the arm holds still with the gripper closed for 3 s (used only for the "monitor stops the robot" clip)."""
import json, os, subprocess, sys
from pathlib import Path
import mujoco, numpy as np
from libero.libero import benchmark
from lerobot.sim.integrations.libero import LiberoEnv

def ff(path, w, h):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "20", "-i", "-",
                             "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

def main(run, out, spec):
    i, _, stop = spec.partition(":"); stop = int(stop) if stop else None
    job = json.load(open(run / f"{i}.json")); Z = np.load(run / f"{i}.npz")
    env = LiberoEnv(benchmark.get_benchmark_dict()["libero_object"](), job["scene"], "libero_object", obs_type="pixels_agent_pos",
                    observation_width=360, observation_height=360)
    env.init_state_id = job["init"]; env._ensure_env(); inner = env._env.env; masses = job.get("masses") or {}; orig = env._env.set_init_state
    def set_state(s):                                    # same mass override as rollout.py
        m = inner.sim.model._model
        for n, o in inner.objects_dict.items():
            k = n.rsplit("_", 1)[0]
            if k in masses:
                b = m.body(o.root_body).id; ids = [j for j in range(m.nbody) if m.body_rootid[j] == b]; f = masses[k] / m.body_subtreemass[b]
                m.body_mass[ids] *= f; m.body_inertia[ids] *= f
        mujoco.mj_setConst(m, inner.sim.data._data); return orig(s)
    env._env.set_init_state = set_state; env.reset(seed=job["seed"])
    m, d = inner.sim.model._model, inner.sim.data._data
    roots = [m.body(inner.objects_dict[n].root_body).id for n in inner.objects_dict]; z0 = d.xpos[roots, 2].copy()
    m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1920
    opt = mujoco.MjvOption(); mujoco.mjv_defaultOption(opt); opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]; opt.sitegroup[:] = 0   # visual geoms only
    nice = mujoco.MjvCamera(); nice.type = mujoco.mjtCamera.mjCAMERA_FREE
    P = d.xpos[[r for r, n in zip(roots, inner.objects_dict) if "basket" not in n]]; nice.lookat[:] = (P.max(0) + P.min(0)) / 2 + [0, 0, .12]
    nice.distance, nice.azimuth, nice.elevation = 1.55, 172, -24
    front = mujoco.MjvCamera(); front.type = mujoco.mjtCamera.mjCAMERA_FIXED; front.fixedcamid = m.camera("agentview").id
    name = f"{run.name}_{i}" + ("_stopped" if stop else "")
    R = [(mujoco.Renderer(m, 1920, 1080), nice, ff(out / f"{name}_portrait_1080x1920.mp4", 1080, 1920)),
         (mujoco.Renderer(m, 1080, 1080), front, ff(out / f"{name}_front_1080x1080.mp4", 1080, 1080))]
    dz, q = [], []; A = Z["act"]; T = stop or len(A)
    for t in range(T + (60 if stop else 0)):
        a = A[t] if t < T else np.array([0, 0, 0, 0, 0, 0, 1.0], np.float32)
        o, *_ = env.step(a)
        if t < T: dz.append(d.xpos[roots, 2] - z0); q.append(o["robot_state"]["gripper"]["qpos"].copy())
        for r, cam, p in R: r.update_scene(d, cam, opt); p.stdin.write(r.render().tobytes())
    for r, _, p in R: p.stdin.close(); p.wait(); r.close()
    e = float(np.abs(np.array(dz) - Z["z"][:T]).max() * 1e3); eq = float(np.abs(np.array(q) - Z["q"][:T]).max() * 1e3)
    env.close(); print(json.dumps(dict(clip=name, max_height_diff_mm=round(e, 4), max_finger_diff_mm=round(eq, 4), matches_record=e < 1 and eq < 1)), flush=True)

if __name__ == "__main__":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[3:]: main(Path(sys.argv[1]), out, s)
