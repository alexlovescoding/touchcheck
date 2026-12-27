"""Print LIBERO's default mass, size and grasp width for every object in libero_object.
Grasp width here is the smallest horizontal extent of the collision geometry in the settled scene pose."""
import json, sys, numpy as np, mujoco
from libero.libero import benchmark
from lerobot.sim.integrations.libero import LiberoEnv
suite = benchmark.get_benchmark_dict()["libero_object"]()
out, scenes = {}, {}
def verts(m, d, g):
    t = m.geom_type[g]; s = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        i = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        v = np.concatenate([np.c_[s[0]*np.cos(a), s[0]*np.sin(a), np.full(48, z*s[1])] for z in (-1, 1)])
    else:
        if t == mujoco.mjtGeom.mjGEOM_SPHERE: s = np.full(3, s[0])
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
for tid in range(suite.n_tasks):
    e = LiberoEnv(suite, tid, "libero_object", obs_type="pixels_agent_pos"); e.reset(seed=0)
    env = e._env.env; m, d = env.sim.model._model, env.sim.data._data
    scenes[tid] = dict(task=suite.get_task(tid).language, objects=list(env.objects_dict), init_states=len(e._init_states))
    for n, o in env.objects_dict.items():
        b = m.body(o.root_body).id; bodies = [i for i in range(m.nbody) if m.body_rootid[i] == b]
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
        V = np.concatenate([verts(m, d, g) for g in gs]) * 1000
        w = [np.ptp(V[:, :2] @ [np.cos(a), np.sin(a)]) for a in np.linspace(0, np.pi, 90, endpoint=False)]
        k = n.rsplit("_", 1)[0]
        out.setdefault(k, dict(mass_g=round(float(m.body_subtreemass[b]) * 1000, 2), width_mm=round(min(w), 1),
            max_width_mm=round(max(w), 1), height_mm=round(float(np.ptp(V[:, 2])), 1), n_col_geoms=len(gs), scenes=[]))["scenes"].append(tid)
    if tid == 0:
        r = env.robots[0]; print("gripper subtree mass", m.body_subtreemass[m.body("gripper0_right_gripper" if False else "gripper0_eef").id] if "gripper0_eef" in [m.body(i).name for i in range(m.nbody)] else None)
        print("robot bodies", [(m.body(i).name, round(float(m.body_mass[i]), 3)) for i in range(m.nbody) if "robot0" in m.body(i).name or "gripper0" in m.body(i).name])
        print("sensors", [m.sensor(i).name for i in range(m.nsensor)], "timestep", m.opt.timestep, "EE force", r.ee_force)
    e.close()
for t, s in scenes.items(): print(t, s)
print(f"{'object':28s}{'mass_g':>9}{'min_w':>8}{'max_w':>8}{'height':>8}{'geoms':>7}")
for k, v in sorted(out.items()): print(f"{k:28s}{v['mass_g']:9.1f}{v['width_mm']:8.1f}{v['max_width_mm']:8.1f}{v['height_mm']:8.1f}{v['n_col_geoms']:7d}")
json.dump(dict(objects=out, scenes=scenes), open(sys.argv[1], "w"), indent=1)
