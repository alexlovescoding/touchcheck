"""One simulated grasp in MuJoCo: close at 5 N, squeeze at 10 N, lift 5 cm, hold.
Each finger carries a 4x4 grid of separate spherical taxels, 5 mm apart, each on its own spring.
The object is a rigid primitive; its softness is put in series with the taxel springs.
Returns noise-free readings; sensor noise is added in analyse.py."""
import numpy as np, mujoco
from objects import OBJ
DT, KPAD, P, RT = 0.0005, 1000.0, 0.005, 0.0025
GRID = [((i - 1.5) * P, (j - 1.5) * P) for i in range(4) for j in range(4)]

def draw(name, rng):
    o = OBJ[name]; s = 1 + 0.02 * rng.standard_normal()
    alt = bool(o["alt"] and rng.random() < 0.3)
    w, b = (o["b"], o["w"]) if alt else (o["w"], o["b"])
    m = o["m"] * (1 + 0.05 * rng.standard_normal()) * (rng.uniform(0.3, 1.0) if o["part"] else 1.0)
    return dict(name=name, shape=o["shape"], alt=alt, w=w * s * 1e-3, b=(b or w) * s * 1e-3, h=o["h"] * s * 1e-3,
                m=m * 1e-3, k=o["k"] * np.exp(0.2 * rng.standard_normal()), dx=5e-3 * rng.uniform(-1, 1),
                dy=5e-3 * rng.uniform(-1, 1), dz=5e-3 * rng.uniform(-1, 1), yaw=4.0 * rng.standard_normal(),
                mu=rng.uniform(0.6, 1.0))

def xml(t):
    k = 1 / (1 / KPAD + 16 / t["k"]); zg = max(t["h"] / 2 + t["dz"], 0.013)
    open0 = t["w"] / 2 + 0.012
    size = f"{t['w']/2} {t['b']/2} {t['h']/2}" if t["shape"] == "box" else f"{t['w']/2} {t['h']/2}"
    gt = "box" if t["shape"] == "box" else "cylinder"
    f = ""
    for s, side in ((1, "R"), (-1, "L")):
        tx = "".join(f'''<body pos="{-s*RT} {y} {z}"><joint name="t{side}{i}" type="slide" axis="{s} 0 0" stiffness="{k}" damping="{2*np.sqrt(k*0.002)}"/>
          <geom name="g{side}{i}" type="sphere" size="{RT}" mass="0.002" contype="2" conaffinity="1" friction="{t['mu']} .005 .0001"/></body>''' for i, (y, z) in enumerate(GRID))
        f += f'''<body name="F{side}" pos="{s*(open0+RT)} 0 0"><joint name="f{side}" type="slide" axis="{-s} 0 0" damping="8"/>
          <geom type="box" size=".004 .012 .012" pos="{s*.012} 0 0" mass=".1" contype="0" conaffinity="0"/>{tx}</body>'''
    return f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="20" noslip_iterations="3"/>
    <default><geom solref=".002 1" solimp=".95 .99 .0005"/></default>
    <worldbody><geom name="floor" type="plane" size="1 1 .1" contype="1" conaffinity="1" friction=".5"/>
    <body name="obj" pos="{t['dx']} {t['dy']} {t['h']/2+1e-4}" euler="0 0 {t['yaw']}"><freejoint/>
      <geom name="obj" type="{gt}" size="{size}" mass="{t['m']}" contype="1" conaffinity="3" friction="{t['mu']} .005 .0001"/></body>
    <body name="hand" pos="0 0 {zg}" gravcomp="1"><joint name="z" type="slide" axis="0 0 1" damping="20"/>
      <geom type="box" size=".01 .01 .01" pos="0 0 .3" mass="1" contype="0" conaffinity="0"/>{f}</body></worldbody>
    <equality><joint joint1="fR" joint2="fL" solref=".002 1"/></equality>
    <actuator><motor joint="fR"/><motor joint="fL"/><position joint="z" kp="20000" kv="600"/></actuator></mujoco>'''

def grasp(t, trace=False):
    M = mujoco.MjModel.from_xml_string(xml(t)); D = mujoco.MjData(M)
    M.body_gravcomp[:] = 1; M.body_gravcomp[M.body("obj").id] = 0
    q = {j: M.joint(j).qposadr[0] for j in ("fR", "fL", "z")}
    gid = {M.geom(f"g{s}{i}").id: (0 if s == "R" else 1, i) for s in "RL" for i in range(16)}
    og = M.geom("obj").id; ob = M.body("obj").id; w0 = t["w"] + 0.024
    steps = lambda s: int(round(s / DT)); cf = np.zeros(6)
    def phase(T, F, z1=None, rec=0.0):
        n, r = steps(T), steps(rec); z0 = D.ctrl[2]; W = []; TX = np.zeros((2, 16)); V = 0.0
        for a in range(n):
            D.ctrl[0] = D.ctrl[1] = F
            if z1 is not None: x = (a + 1) / n; D.ctrl[2] = z0 + (z1 - z0) * x * x * (3 - 2 * x)
            mujoco.mj_step(M, D)
            if a >= n - r:
                W.append(w0 - D.qpos[q["fR"]] - D.qpos[q["fL"]])
                for c in range(D.ncon):
                    con = D.contact[c]; g = con.geom[0] if con.geom[1] == og else con.geom[1]
                    if g in gid and og in con.geom:
                        mujoco.mj_contactForce(M, D, c, cf)
                        fw = con.frame.reshape(3, 3).T @ cf[:3]
                        if con.geom[1] != og: fw = -fw            # force on the object
                        fi = gid[g]; TX[fi] += abs(fw[0]) / r; V += fw[2] / r
        return (np.mean(W) if W else None), TX, V
    phase(0.35, 5.0); w5, T5, _ = phase(0.10, 5.0, rec=0.05)
    w10, T10, _ = phase(0.25, 10.0, rec=0.05)
    zi = D.xpos[ob][2]
    phase(0.5, 10.0, z1=0.05); phase(0.3, 10.0)
    wl, TL, V = phase(0.2, 10.0, rec=0.1)
    return dict(w5=w5, w10=w10, wl=wl, load=V, tac=TL, ok=bool(D.xpos[ob][2] - zi > 0.045), rise=D.xpos[ob][2] - zi,
                f5=T5.sum(1), f10=TL.sum(1))
