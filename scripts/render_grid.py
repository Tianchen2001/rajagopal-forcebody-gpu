"""Render the rollouts of rollout_grid.py: the N worlds of one checkpoint in one scene (a grid of walkers), several checkpoints side by side.

--view world (default): the walkers move overground (the clip is in the belt frame, as in training) and the camera follows the
reference pelvis; a terminated walker stays where it fell and drops behind. --view track: every walker is held at its slot, as on a
treadmill. --bones <subject.osim>: Rajagopal bone meshes instead of the stick figure (as render_clip.py --bones). Blue = running,
red = terminated (frozen in the pose where training would have reset it), grey = reached the end. A faint grey reference walker can
be drawn in every slot with --ref.

  MUJOCO_GL=egl uv run python scripts/render_grid.py <model.xml> out/RUN/grid_500.npz out/RUN/grid_1000.npz out/RUN/grid_4999.npz --mp4 out/RUN/grid.mp4
     [--bones models/P013_split0_pass2.osim] [--view world|track] [--cols 4] [--t1 6] [--speed 0.5] [--labels "iter 500" ...] [--png_at 2.0]   (--png_at: also save a still at that time [s])
"""
import argparse
import json
import os

import imageio.v2 as imageio
import mujoco
import numpy as np
from numpy.polynomial import polynomial as P
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("grids", nargs="+")
ap.add_argument("--mp4", required=True)
ap.add_argument("--labels", nargs="*", default=None)
ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--dx", type=float, default=1.3, help="spacing of the grid rows along the walking direction [m]")
ap.add_argument("--dy", type=float, default=0.9, help="spacing of the grid columns sideways [m]")
ap.add_argument("--t1", type=float, default=None, help="end of the video [s after the start]")
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=560)
ap.add_argument("--azimuth", type=float, default=150.0)
ap.add_argument("--elevation", type=float, default=-22.0)
ap.add_argument("--distance", type=float, default=None)
ap.add_argument("--ref", action="store_true", help="draw the reference as a faint grey walker in every slot")
ap.add_argument("--view", choices=["world", "track"], default="world")
ap.add_argument("--bones", default=None, help="subject osim: draw the walkers with the Rajagopal bone meshes")
ap.add_argument("--geometry", default=None, help="folder with the bone meshes (*.vtp.ply); default: the one inside nimblephysics")
ap.add_argument("--png_at", type=float, nargs="*", default=None)
args = ap.parse_args()

meta = json.load(open(os.path.splitext(args.xml)[0] + ".json"))
names = meta["dof_names"]
m = mujoco.MjModel.from_xml_path(args.xml)
d = mujoco.MjData(m)
adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in names])
coup = [(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c["joint"])], names.index(c["driver"]), np.array(c["polycoef"])) for c in meta["couplings"]]
TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
SEG = []
for b in range(1, m.nbody):
    p = m.body_parentid[b]
    if p > 0:
        SEG.append((p, np.zeros(3), b, np.zeros(3)))
    if not np.any(m.body_parentid == b):
        SEG.append((b, np.zeros(3), b, 2.0 * m.body_ipos[b]))
torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
HEAD = (torso, 1.9 * m.body_ipos[torso])
SEG.append((torso, np.zeros(3), *HEAD))


def fk(q):
    Q = np.zeros(m.nq)
    Q[adr] = q
    for a_, k_, c_ in coup:
        Q[a_] = P.polyval(q[k_], c_)
    d.qpos[:] = Q
    mujoco.mj_kinematics(m, d)
    X, R = d.xpos.copy(), d.xmat.reshape(-1, 3, 3)
    pt = lambda b, loc: TO_ZUP @ (X[b] + R[b] @ loc)
    return [(pt(b0, l0), pt(b1, l1)) for b0, l0, b1, l1 in SEG], pt(*HEAD), TO_ZUP @ X[1]


G = [np.load(g, allow_pickle=False) for g in args.grids]
labels = args.labels or [f"iter {int(g['ckpt'])}" for g in G]
dt = float(G[0]["dt"])
q_ref = G[0]["q_ref"].astype(np.float64)
N = G[0]["q"].shape[1]
rows = int(np.ceil(N / args.cols))
# walking direction from the reference pelvis (horizontal, z-up frame); a belt/treadmill clip falls back to +x
_, _, p0 = fk(q_ref[0])
_, _, p1 = fk(q_ref[-1])
fwd = (p1 - p0) * np.array([1, 1, 0])
fwd = fwd / np.linalg.norm(fwd) if np.linalg.norm(fwd) > 0.5 else np.array([1.0, 0, 0])
side = np.cross([0, 0, 1.0], fwd)
slot = [(-(i // args.cols) + (rows - 1) / 2) * args.dx * fwd + ((i % args.cols) - (args.cols - 1) / 2) * args.dy * side for i in range(N)]

scene_xml = """<mujoco><visual><global offwidth="%d" offheight="%d"/><headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6"/><quality shadowsize="4096"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.90 0.92 0.95" width="64" height="64"/><texture name="g" type="2d" builtin="checker" rgb1="0.93 0.93 0.94" rgb2="0.88 0.88 0.89" width="256" height="256"/>
<material name="g" texture="g" texuniform="true" texrepeat="2 2" reflectance="0"/></asset>
<worldbody><light name="sun" pos="0 0 6" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0 0 0"/><geom type="plane" size="0 0 0.1" material="g"/></worldbody></mujoco>""" % (args.width, args.height)
sm = mujoco.MjModel.from_xml_string(scene_xml)
sd = mujoco.MjData(sm)
mujoco.mj_forward(sm, sd)
ren = mujoco.Renderer(sm, args.height, args.width, max_geom=20000)
cam = mujoco.MjvCamera()
cam.azimuth, cam.elevation = args.azimuth, args.elevation
cam.distance = args.distance or 2.2 + 1.1 * max(rows * args.dx, args.cols * args.dy)
cam.lookat[:] = [0.0, 0.0, 0.75]
vm = None
if args.bones:
    import importlib.util
    import xml.etree.ElementTree as ET

    geo = args.geometry or os.path.join(os.path.dirname(importlib.util.find_spec("nimblephysics").origin), "models", "rajagopal_data", "Geometry")
    assert os.path.isdir(geo), f"bone mesh folder not found: {geo} (pass --geometry)"

    def load_ply(path):  # binary little-endian PLY with polygon faces, as shipped with nimblephysics
        b = open(path, "rb").read()
        h = b.index(b"end_header\n") + 11
        head = b[:h].decode()
        nv, nf = int(head.split("element vertex ")[1].split()[0]), int(head.split("element face ")[1].split()[0])
        V = np.frombuffer(b, "<f4", nv * 3, h).reshape(nv, 3).astype(np.float64)
        o, Fc = h + nv * 12, []
        for _ in range(nf):
            k = b[o]
            idx = np.frombuffer(b, "<i4", k, o + 1)
            o += 1 + 4 * k
            Fc += [(idx[0], idx[j], idx[j + 1]) for j in range(1, k - 1)]
        return V, np.array(Fc, dtype=np.int32)

    root = ET.parse(args.xml).getroot()
    for tag in ("equality", "actuator", "contact", "sensor", "keyframe"):
        for e in root.findall(tag):
            root.remove(e)
    wb = root.find("worldbody")
    kids = list(wb)
    for e in kids:
        wb.remove(e)
    up = ET.SubElement(wb, "body", name="zup", quat="0.7071067811865476 0.7071067811865476 0 0")
    for e in kids:
        up.append(e)
    ET.SubElement(wb, "light", name="sun", pos="0 0 6", dir="0 0 -1", diffuse="0.45 0.45 0.45", specular="0 0 0")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 0.1", material="g", rgba="1 1 1 1", contype="0", conaffinity="0")
    vis = root.find("visual") if root.find("visual") is not None else ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth=str(args.width), offheight=str(args.height))
    ET.SubElement(vis, "headlight", ambient="0.45 0.45 0.45", diffuse="0.6 0.6 0.6")
    asset = root.find("asset") if root.find("asset") is not None else ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="1 1 1", rgb2="0.90 0.92 0.95", width="64", height="64")
    ET.SubElement(asset, "texture", name="g", type="2d", builtin="checker", rgb1="0.93 0.93 0.94", rgb2="0.88 0.88 0.89", width="256", height="256")
    ET.SubElement(asset, "material", name="g", texture="g", texuniform="true", texrepeat="2 2", reflectance="0")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for g0 in spec.geoms:
        if g0.name != "floor":
            g0.rgba = [0, 0, 0, 0]
    nmesh, missing = 0, []
    for body in ET.parse(args.bones).iter("Body"):
        sb = next((b for b in spec.bodies if b.name == body.get("name")), None)
        if sb is None:
            continue
        for me in body.iter("Mesh"):
            f = os.path.join(geo, me.find("mesh_file").text + ".ply")
            if not os.path.isfile(f):
                missing.append(os.path.basename(f))
                continue
            V, Fc = load_ply(f)
            if len(V) < 4 or len(Fc) < 1:
                continue
            ms = spec.add_mesh()
            ms.name = f"bone{nmesh}"
            ms.uservert = (V * np.array(me.find("scale_factors").text.split(), float)).flatten()
            ms.userface = Fc.flatten()
            ms.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            g = sb.add_geom()
            g.name, g.type, g.meshname = f"bone{nmesh}", mujoco.mjtGeom.mjGEOM_MESH, ms.name
            g.contype, g.conaffinity, g.rgba, g.density = 0, 0, [0.9, 0.87, 0.78, 1.0], 0.0
            nmesh += 1
    vm = spec.compile()
    vd = mujoco.MjData(vm)
    vadr = np.array([vm.jnt_qposadr[mujoco.mj_name2id(vm, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in names])
    vcoup = [(vm.jnt_qposadr[mujoco.mj_name2id(vm, mujoco.mjtObj.mjOBJ_JOINT, c["joint"])], names.index(c["driver"]), np.array(c["polycoef"])) for c in meta["couplings"]]
    bone_ids = {mujoco.mj_name2id(vm, mujoco.mjtObj.mjOBJ_GEOM, f"bone{i}") for i in range(nmesh)}
    ren = mujoco.Renderer(vm, args.height, args.width, max_geom=40000)
    vopt, vpert = mujoco.MjvOption(), mujoco.MjvPerturb()
    print(f"bones: {nmesh} meshes from {geo}" + (f"; not found: {missing}" if missing else ""))

    def vpose(q):
        vd.qpos[:] = 0.0
        vd.qpos[vadr] = q
        for a_, k_, c_ in vcoup:
            vd.qpos[a_] = P.polyval(q[k_], c_)
        mujoco.mj_kinematics(vm, vd)

try:
    FONT = ImageFont.load_default(size=22)
except TypeError:
    FONT = ImageFont.load_default()
BLUE, RED, GREY, REF = (0.16, 0.45, 0.80, 1.0), (0.85, 0.27, 0.22, 1.0), (0.55, 0.57, 0.60, 1.0), (0.5, 0.5, 0.5, 0.18)


def capsule(scn, a, b, w, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, a, b)
    scn.ngeom += 1


def ball(scn, p, r, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, r), p, np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scn.ngeom += 1


def walker(scn, q, shift, rgba, w=0.022):
    if vm is not None:                                       # bone meshes of the twin at pose q, moved by shift
        vpose(q)
        n0 = scn.ngeom
        mujoco.mjv_addGeoms(vm, vd, vopt, vpert, int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scn)
        bone_rgba = rgba if rgba[3] < 1 else ((0.90, 0.87, 0.78, 1.0) if rgba == BLUE else tuple(0.55 * np.array(rgba[:3]) + 0.45) + (1.0,))
        for g in scn.geoms[n0:scn.ngeom]:
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in bone_ids:
                g.pos[:] = g.pos + shift
                g.rgba[:] = bone_rgba
            else:
                g.rgba[:] = 0.0
        return
    segs, head, _ = fk(q)
    for a_, b_ in segs:
        capsule(scn, a_ + shift, b_ + shift, w, rgba)
    ball(scn, head + shift, 0.085 if w > 0.015 else 0.07, rgba)


def panel(g, label, k):
    Q, death, t0 = g["q"], g["death"], g["t0"]
    kk = min(k, len(Q) - 1)
    _, _, pc = fk(q_ref[min(int(t0.min()) + kk, len(q_ref) - 1)])
    if args.view == "world":                                   # camera follows the reference pelvis, walkers move overground
        cam.lookat[:] = [pc[0], pc[1], 0.75]
    if vm is not None:
        vm.light_pos[0] = [cam.lookat[0], cam.lookat[1], 6.0]
        vd.qpos[:] = 0.0; mujoco.mj_kinematics(vm, vd)
        ren.update_scene(vd, cam)
    else:
        sm.light_pos[0] = [cam.lookat[0], cam.lookat[1], 6.0]
        ren.update_scene(sd, cam)
    scn = ren.scene
    for g in scn.geoms[:scn.ngeom]:                           # the twin geoms of the base scene stay hidden
        if vm is not None and g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in bone_ids:
            g.rgba[:] = 0.0
    alive = 0
    for i in range(N):
        t_ref = min(int(t0[i]) + kk, len(q_ref) - 1)
        _, _, pr = fk(q_ref[t_ref])
        shift = slot[i] - (pr * np.array([1, 1, 0]) if args.view == "track" else 0.0)   # track: every walker held at its slot
        dead = 0 <= death[i] <= kk
        done = death[i] < 0 and kk >= len(Q) - 1
        alive += not dead
        if args.ref:
            walker(scn, q_ref[t_ref], shift, REF, 0.012)
        qi = Q[min(death[i], kk)] [i] if dead else Q[kk, i]
        if dead and args.view == "track":                      # frozen in its slot at the pose where it terminated
            shift = slot[i] - fk(q_ref[min(int(t0[i]) + int(death[i]), len(q_ref) - 1)])[2] * np.array([1, 1, 0])
        walker(scn, qi, shift, RED if dead else (GREY if done else BLUE))
    img = Image.fromarray(ren.render())
    ImageDraw.Draw(img).text((14, 10), f"{label}    {alive}/{N}", fill=(30, 30, 30), font=FONT)
    return np.asarray(img)


T = max(len(g["q"]) for g in G)
t1 = min(args.t1 if args.t1 is not None else (T - 1) * dt, (T - 1) * dt)
times = np.arange(0.0, t1 + 1e-9, args.speed / args.fps)
w = imageio.get_writer(args.mp4, fps=args.fps, quality=8, macro_block_size=2)
stills = sorted(args.png_at or [])
for tt in times:
    k = int(round(tt / dt))
    frame = np.concatenate([panel(g, lb, k) for g, lb in zip(G, labels)], axis=1)
    w.append_data(frame)
    while stills and tt >= stills[0] - 1e-9:
        p = os.path.splitext(args.mp4)[0] + f"_t{stills[0]:.1f}.png"
        Image.fromarray(frame).save(p); print(f"wrote {p}")
        stills.pop(0)
w.close()
print(f"wrote {args.mp4}: {len(times)} frames, {len(G)} panels x {N} walkers (blue running, red terminated, grey reached the end)")
