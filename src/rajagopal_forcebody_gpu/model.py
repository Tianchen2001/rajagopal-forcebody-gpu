"""Model for MuJoCo Warp: the CPU model of FBContactEnv, built again in memory with the planes on mocap bodies.

MuJoCo Warp keeps the pose of geoms of the world body fixed, so the two calibrated planes (one per foot, height changes
every frame) sit on mocap bodies here and are moved through mocap_pos, which is per world. The spheres stay on the feet and
are moved through geom_pos, which MuJoCo Warp stores per world. Dynamics, locks and contact parameters are those of the CPU model.
"""
import mujoco
import numpy as np

UP = 1


def build_model(xml, names, locked, q0, contact_bodies, dt, contact=None):
    """contact: None (no ground model) or the parameters of the contact geoms of the CPU model: dict(solref, solimp, friction, condim, radius)"""
    spec = mujoco.MjSpec.from_file(xml)
    for i in locked:
        e_ = spec.add_equality()
        e_.type, e_.objtype, e_.name1 = mujoco.mjtEq.mjEQ_JOINT, mujoco.mjtObj.mjOBJ_JOINT, names[i]
        e_.data[0] = float(q0[i])
        e_.solref, e_.solimp = [0.005, 1.0], [0.9999, 0.9999, 0.001, 0.5, 2.0]
    if contact is not None:
        quat = [np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0]            # plane normal along +y (up)
        for c, bname in enumerate(contact_bodies):
            bit = 2 << c
            common = dict(condim=int(contact["condim"]), friction=[float(x) for x in contact["friction"]], solref=[float(x) for x in contact["solref"]], solimp=[float(x) for x in contact["solimp"]])
            mb = spec.worldbody.add_body(name=f"fb_ground_{c}", mocap=True, pos=[0.0, -100.0, 0.0])
            mb.add_geom(name=f"fb_plane_{c}", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5.0, 5.0, 0.1], quat=quat, contype=0, conaffinity=bit, rgba=[0.5, 0.5, 0.5, 0.2], **common)
            spec.body(bname).add_geom(name=f"fb_point_{c}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[float(contact["radius"]), 0, 0], contype=bit, conaffinity=0, rgba=[0.9, 0.2, 0.2, 1], **common)
    m = spec.compile()
    m.opt.timestep, m.opt.integrator = dt, mujoco.mjtIntegrator.mjINT_EULER
    m.opt.disableflags = 0 if contact is not None else int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    return m
