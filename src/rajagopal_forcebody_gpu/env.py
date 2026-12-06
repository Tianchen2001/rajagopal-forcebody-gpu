"""Batched tracking environment on MuJoCo Warp, same physics and task definition as the CPU environment of rajagopal_forcebody.

Everything that was validated on the CPU is taken from there and only moved to the device: the exported clip (reference,
paired torques, pelvis residual, knee preload, foot wrench at the ankle) and the calibration of the ground model of the CPU project:
ground="contact" FBContactEnv; "support" / "flat" FBSupportEnv (flat = share 0); "spheres" FBSoleEnv; "none" no ground. Per step, for every world:
  1. kinematics of the current state (ankle position for the foot wrench),
  2. forces of frame t: pelvis residual + policy torque in ctrl, knee preload in qfrc_applied (slope at the current knee angle),
     foot wrench by time on the foot body, plane heights of frame t through mocap_pos,
  3. one MuJoCo Warp step (Euler, 10 ms), then reward / termination / observation exactly as in the CPU environment.
Action modes: "torque" (action * scale), "residual" (paired torque by time + action * scale * res_scale) and "id" (inverse dynamics at the
current state with the measured constraint force + action * scale * res_scale). The PD-target mode of the CPU
environment is not ported (it needs the reduced mass matrix per world).
"""
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from rajagopal_forcebody.contact_env import OFF, FBContactEnv
from rajagopal_forcebody.env import FBTrackEnv
from rajagopal_forcebody.sole_env import FBSoleEnv
from rajagopal_forcebody.support_env import OFF as SUP_OFF
from rajagopal_forcebody.support_env import FBSupportEnv

from .model import UP, build_model, build_sole_model

GROUNDS = ("contact", "support", "flat", "spheres", "none")
SOLE = ("support", "flat", "spheres")                             # grounds with the sphere sole on a flat plane (support_env.py / sole_env.py of the CPU project)


def make_cpu(xml, clip, ground, tc=0.02, rho=0.9, **kw):
    """the CPU environment whose calibration and contact geoms the Warp environment copies"""
    if ground == "contact":
        return FBContactEnv(xml, clip, tc=tc, rho=rho, **kw)
    if ground == "support":
        return FBSupportEnv(xml, clip, **kw)
    if ground == "flat":
        return FBSupportEnv(xml, clip, share=0.0, clear=0.0, fade=(0.001, 0.012), **kw)
    if ground == "spheres":
        return FBSoleEnv(xml, clip, **kw)
    return FBTrackEnv(xml, clip, **kw)


class FBWarpEnv:
    def __init__(self, xml, clip, num_envs, device="cuda:0", ground="contact", action_mode="torque", tc=0.02, rho=0.9, rate_w=0.0, obs_last_action=True,
                 term_rot=1.0, term_pos=0.5, horizon=500, rsi=True, future=None, seed=0, cpu=None, id_wn=0.0, res_scale=1.0, id_root=0.0, id_root_up=True, root_action=False, root_scale=1.0, root_w=0.0, obs_grf=False):
        wp.config.quiet = True
        self.N, self.device, self.ground, self.action_mode = num_envs, torch.device(device), ground, action_mode
        self.wp_device = wp.get_device(device)
        kw = dict(action_mode="residual", rsi=False, horizon=10**9)
        if future is not None:
            kw["future"] = future
        assert ground in GROUNDS, ground
        if cpu is None:                                             # pass cpu=<another environment>.cpu to reuse a calibration (it takes a while for the sole grounds)
            cpu = make_cpu(xml, clip, ground, tc=tc, rho=rho, **kw)
        self.sole = ground in SOLE
        if ground == "contact":
            assert cpu.point == "ankle" and all(np.ptp(cpu.c_loc[cpu.c_on[:, c], c], axis=0).max() < 1e-9 for c in range(2)), "the contact point must be fixed in the foot (ankle joint centre)"
        self.cpu = cpu                                              # kept for the consistency checks
        cpu_foot_names = {mujoco.mj_id2name(cpu.m, mujoco.mjtObj.mjOBJ_GEOM, g_): c_ for g_, c_ in cpu.foot_of.items()} if self.sole else {}
        z = np.load(clip, allow_pickle=False)
        self.names, self.T, self.dt = cpu.names, cpu.T, cpu.dt
        par = None
        if ground == "contact":                                   # contact parameters are read from the CPU model, so the two can never disagree
            gc = cpu.gp[0]
            par = dict(solref=cpu.m.geom_solref[gc], solimp=cpu.m.geom_solimp[gc], friction=cpu.m.geom_friction[gc], condim=cpu.m.geom_condim[gc], radius=cpu.m.geom_size[gc, 0])
            self.contact_par = par
            self.n_unengaged = int((cpu.c_on & (cpu.c_f[..., UP] < 0.5 * rho * cpu.FW[:, :, UP].T)).sum())    # loaded frames on which the calibrated contact carries (almost) nothing
        if self.sole:
            self.m = build_sole_model(xml, cpu, [str(b) for b in z["contact_bodies"]], cpu.dt)
        else:
            self.m = build_model(xml, cpu.names, cpu.locked, z["q_ref"][0], [str(b) for b in z["contact_bodies"]], cpu.dt, contact=par)
        m = self.m
        assert m.nv == cpu.m.nv and np.allclose(m.body_mass[: cpu.m.nbody], cpu.m.body_mass) and np.allclose(m.body_inertia[: cpu.m.nbody], cpu.m.body_inertia)
        tt = lambda x, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=self.device)
        self.adr = tt(cpu.adr, torch.long)
        self.act = tt(cpu.act, torch.long)
        self.ctrl_idx, self.ROT = tt(cpu.ctrl_idx, torch.long), tt(cpu.ROT, torch.long)
        self.locked = tt(cpu.locked, torch.long)
        self.q_ref, self.qd_ref, self.qpos_ref, self.qvel_ref = tt(cpu.q_ref), tt(cpu.qd_ref), tt(cpu.qpos_ref), tt(cpu.qvel_ref)
        tau = cpu.tau_ff.copy()
        tau[:, cpu.locked] = 0.0                                    # locked joints are held by their constraints
        self.tau_ff, self.fol = tt(tau), tt(cpu.fol)
        self.scale = tt(cpu.scale)
        if self.sole:                                             # wrench by time: measured minus what the solver contact gives on the reference
            FW, MF = cpu.FW - cpu.SF, cpu.MF - cpu.SM
        else:
            FW, MF = (cpu.FWc, cpu.MFc) if ground == "contact" else (cpu.FW, cpu.MF)
        self.FW, self.MF = tt(FW.transpose(1, 0, 2)), tt(MF.transpose(1, 0, 2))      # (T, foot, 3)
        self.bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(b)) for b in z["contact_bodies"]]
        self.AJ = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_" + str(b)[-1]) for b in z["contact_bodies"]]
        self.fol_adr = tt([a for a, _, _ in cpu.coup], torch.long)
        self.fol_knee = tt([cpu.adr[k] for _, k, _ in cpu.coup], torch.long)
        self.fol_dcoef = tt(np.stack([np.pad(dc, (0, 4 - len(dc))) for dc in cpu.dcoup]))    # derivative of the coupling polynomial, ascending powers
        if ground == "contact":
            gp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"fb_point_{c}") for c in range(2)]
            for c in range(2):
                m.geom_pos[gp[c]] = cpu.c_loc[cpu.c_on[:, c], c][0]
            self.c_h = tt(np.where(cpu.c_on, cpu.c_h, OFF))         # (T, foot)
            self.mocap_id = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"fb_ground_{c}")] for c in range(2)]
        ncon, nj = 8, m.neq + 16
        self.margin = None
        if self.sole:
            K = len(cpu.centres[0])
            ncon, nj = 2 * K + 4, m.neq + 3 * 2 * K + 8             # every sphere can touch the plane (3 rows each with friction), plus the two support points
            self.centres = tt(np.array(cpu.centres))                # (foot, K, 3) sphere centres in the foot frame
            self.ref_low = tt(cpu.ref_low)                          # (T, foot) height of the lowest sphere centre on the reference
            self.fade = cpu.fade
            if ground in ("support", "flat"):
                self.c_h = tt(np.where(cpu.sup_h > SUP_OFF / 2, cpu.sup_h, SUP_OFF))
                self.mocap_id = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"sup_ground_{c}")] for c in range(2)]
            else:                                                 # spheres: contact margin of every sphere by time
                self.sph_ids = tt([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"sole_{c}_{k}") for c in range(2) for k in range(K)], torch.long)
                self.margin = tt(cpu.margin.reshape(cpu.T, -1))     # (T, 2K), same order as sph_ids
        with wp.ScopedDevice(self.wp_device):
            self.mw = mjw.put_model(m)
            self.dw = mjw.make_data(m, nworld=num_envs, nconmax=ncon, njmax=nj)
            if self.margin is not None:                           # one margin row per world
                self.mw.geom_margin = wp.array(np.tile(m.geom_margin[None], (num_envs, 1)), dtype=float)
                self.geom_margin = wp.to_torch(self.mw.geom_margin)
        v = lambda name: wp.to_torch(getattr(self.dw, name))          # zero-copy views of the Warp arrays
        self.qpos, self.qvel, self.ctrl, self.qfrc, self.xfrc = v("qpos"), v("qvel"), v("ctrl"), v("qfrc_applied"), v("xfrc_applied")
        self.xanchor, self.xipos, self.warm = v("xanchor"), v("xipos"), v("qacc_warmstart")
        self.mocap_pos = v("mocap_pos") if ground in ("contact", "support", "flat") else None
        self.xpos, self.xquat = v("xpos"), v("xquat")
        assert UP == 1
        self.gate = torch.ones(num_envs, 2, device=self.device)
        self.rate_w, self.obs_last_action = rate_w, obs_last_action
        self.res_scale, self.id_wn, self.id_root = float(res_scale), float(id_wn), float(id_root)
        self.root_extra = torch.zeros(num_envs, 6, device=self.device)   # id mode: pelvis force applied beyond the residual by time
        self.root_mask = torch.ones(6, device=self.device)               # which pelvis components are recomputed with id_root (3 moments, then force x, up, z)
        if not id_root_up:
            self.root_mask[3 + UP] = 0.0                                 # no recomputed force along gravity: the weight has to be carried by the ground
        if action_mode == "id":                                   # online inverse dynamics as the base torque (see _id_torque)
            nv = m.nv
            self.pa, self.ja, self.lock_adr = self.adr[:6], self.adr[self.ctrl_idx], self.adr[self.locked]
            self.AREF = tt(np.vstack([np.diff(cpu.qvel_ref, axis=0) / cpu.dt, np.zeros((1, nv))]))      # paired acceleration of the reference, all dofs
            self.fol_d2 = torch.stack([self.fol_dcoef[:, 1], 2 * self.fol_dcoef[:, 2], 3 * self.fol_dcoef[:, 3]], dim=1)
            QC = np.zeros((cpu.T, nv))                              # constraint force on the reference with the paired torques: start value after a reset
            for t_ in range(cpu.T - 1):
                cpu.reset(options={"t0": t_})
                cpu.apply_forces(np.zeros(cpu.action_space.shape), t_)
                mujoco.mj_forward(cpu.m, cpu.d)
                QC[t_] = cpu.d.qfrc_constraint
            self.QC_ref = tt(QC)
            if self.sole:                                         # what the solver contact gives on the reference, per frame: its change from frame to frame is known
                S_F, S_M = cpu.SF.transpose(1, 0, 2), cpu.SM.transpose(1, 0, 2)
            elif ground == "contact":
                S_F, S_M = cpu.c_f, cpu.c_mom
            else:
                S_F = S_M = np.zeros((cpu.T, 2, 3))
            self.dSF = tt(np.vstack([np.zeros((1, 2, 3)), np.diff(S_F, axis=0)]))
            self.dSM = tt(np.vstack([np.zeros((1, 2, 3)), np.diff(S_M, axis=0)]))
            with wp.ScopedDevice(self.wp_device):
                self._vec, self._res = wp.zeros((num_envs, nv), dtype=float), wp.zeros((num_envs, nv), dtype=float)
            self.vec, self.res = wp.to_torch(self._vec), wp.to_torch(self._res)
            self.qfrc_smooth, self.qfrc_constraint = v("qfrc_smooth"), v("qfrc_constraint")
            self.qc = torch.zeros(num_envs, nv, device=self.device)
            self.fresh = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.term_rot, self.term_pos, self.horizon, self.rsi, self.future = term_rot, term_pos, horizon, rsi, tuple(cpu.future)
        self.nA = len(cpu.ctrl_idx)
        # pelvis as an actuated dof: 6 more actions (3 moments, 3 forces, in the order of the pelvis coordinates) on top of the pelvis base force
        self.root_action, self.root_scale, self.root_w = bool(root_action), float(root_scale), float(root_w)
        self.root_s = tt(np.maximum(1.5 * np.abs(cpu.tau_ff[:, :6]).max(0), 5.0))      # same rule as the joints: 1.5 x the largest paired pelvis residual
        self.root_norm = tt([cpu.bw * 1.0] * 3 + [cpu.bw] * 3)                           # penalty units: body weight for forces, body weight x 1 m for moments
        self.root_force = torch.zeros(num_envs, 6, device=self.device)                   # total generalized force applied on the pelvis in the last step
        self.root_policy = torch.zeros(num_envs, 6, device=self.device)                  # the part of it that the policy asked for
        self.num_actions = self.nA + (6 if self.root_action else 0)
        # ground reaction of the simulation per foot (read_grf): which contact geoms belong to which foot
        foot_geom = np.full(m.ngeom, -1)
        if ground != "none":
            for g_ in range(m.ngeom):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_) or ""
                if self.sole and nm in cpu_foot_names:
                    foot_geom[g_] = cpu_foot_names[nm]
                elif nm.startswith("fb_point_"):
                    foot_geom[g_] = int(nm[-1])
        self.foot_geom = tt(foot_geom, torch.long)
        self.F_meas = tt(cpu.FW.transpose(1, 0, 2))                                      # (T, foot, 3) measured ground reaction
        self.M_meas = tt(cpu.MF.transpose(1, 0, 2))                                      # its moment about the ankle of the reference
        self.obs_grf, self.bw = bool(obs_grf), float(cpu.bw)
        self.grf_F, self.grf_M = torch.zeros(num_envs, 2, 3, device=self.device), torch.zeros(num_envs, 2, 3, device=self.device)   # ground wrench of the last step (observation)
        self.ncmax = int(self.dw.naconmax)
        with wp.ScopedDevice(self.wp_device):
            self._con_ids, self._con_out = wp.array(np.arange(self.ncmax, dtype=np.int32), dtype=wp.int32), wp.zeros(self.ncmax, dtype=wp.spatial_vector)
        self.con_out, self.con_rng = wp.to_torch(self._con_out), torch.arange(self.ncmax, device=self.device)
        self.nacon = wp.to_torch(self.dw.nacon)
        self.con_geom, self.con_world, self.con_pos = wp.to_torch(self.dw.contact.geom), wp.to_torch(self.dw.contact.worldid), wp.to_torch(self.dw.contact.pos)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.t = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.steps = torch.zeros_like(self.t)
        self.a_prev = torch.zeros(num_envs, self.num_actions, device=self.device)
        self.has_prev = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.reset_idx(torch.arange(num_envs, device=self.device))
        self.num_obs = self.obs().shape[1]

    # ---- state ---------------------------------------------------------------------------------
    def reset_idx(self, ids, t0=None):
        if len(ids) == 0:
            return
        if t0 is None:
            t0 = torch.randint(0, self.T - 20, (len(ids),), generator=self.gen, device=self.device) if self.rsi else torch.zeros(len(ids), dtype=torch.long, device=self.device)
        self.t[ids], self.steps[ids] = t0, 0
        self.qpos[ids], self.qvel[ids] = self.qpos_ref[t0], self.qvel_ref[t0]
        self.warm[ids] = 0.0
        self.a_prev[ids], self.has_prev[ids] = 0.0, False
        if self.action_mode == "id":
            self.qc[ids], self.fresh[ids] = self.QC_ref[t0], True
        if self.obs_grf:                                              # on the reference the simulated wrench is the measured one
            self.grf_F[ids], self.grf_M[ids] = self.F_meas[t0], self.M_meas[t0]

    def obs(self):
        q, v = self.qpos[:, self.adr], self.qvel[:, self.adr]
        t = self.t.clamp(max=self.T - 1)
        parts = [q[:, 6:], q[:, 0:3], q[:, 3 + UP: 4 + UP], 0.1 * v[:, 6:], v[:, 0:6]]
        for k in self.future:
            tk = (t + k).clamp(max=self.T - 1)
            parts += [self.q_ref[tk] - q, 0.1 * self.qd_ref[tk][:, 6:]]
        if self.obs_grf:                                              # ground wrench per foot: what the simulation gave in the last step, and the measured one of this frame
            parts += [self.grf_F.flatten(1) / self.bw, self.grf_M.flatten(1) / (0.1 * self.bw), self.F_meas[t].flatten(1) / self.bw, self.M_meas[t].flatten(1) / (0.1 * self.bw)]
        if self.obs_last_action:
            parts.append(self.a_prev)
        return torch.cat(parts, dim=1)

    def _mul_m(self, x):
        self.vec.copy_(x)
        mjw.mul_m(self.mw, self.dw, self._res, self._vec)
        return self.res.clone()

    def _id_torque(self, t):
        """Joint torques from inverse dynamics at the CURRENT state. Joints: acceleration of the reference (no feedback; id_wn > 0 adds a
        critically damped PD back to the reference at that frequency). Pelvis, id_root = 0: no force beyond the residual by time, its acceleration is
        whatever the forces produce. id_root = 1: the pelvis force is recomputed at the current state as well, so that the pelvis
        too gets the acceleration of the reference (the extra force is kept in self.root_extra); values between blend the two. With
        id_root_up = False the vertical force is left out of that: along gravity the pelvis only gets the residual by time and its vertical acceleration is whatever the ground gives. Constraint force (contact, locks, knee coupling): the one MEASURED in the previous step, plus
        the known change of the solver contact on the reference from the last frame to this one. On the reference this returns
        the paired torques. Called with all forces by time already set and zero joint torque in ctrl."""
        N = self.N
        use = (~self.fresh).float().unsqueeze(1)
        extra = torch.zeros_like(self.xfrc)
        for c, b in enumerate(self.bodies):
            F, M = self.dSF[t, c] * use, self.dSM[t, c] * use
            arm = self.xanchor[:, self.AJ[c]] - self.xipos[:, b]
            extra[:, b, :3], extra[:, b, 3:] = F, M + torch.cross(arm, F, dim=1)
        self.xfrc += extra
        mjw.com_pos(self.mw, self.dw); mjw.crb(self.mw, self.dw); mjw.transmission(self.mw, self.dw)
        mjw.fwd_velocity(self.mw, self.dw); mjw.fwd_actuation(self.mw, self.dw); mjw.fwd_acceleration(self.mw, self.dw, factorize=True)
        rhs = self.qfrc_smooth + self.qc
        self.xfrc -= extra
        q, v = self.qpos[:, self.adr], self.qvel[:, self.adr]
        wp_ = 2 * np.pi * self.id_wn
        a = self.AREF[t].clone()
        a[:, self.adr] += 2 * wp_ * (self.qd_ref[t] - v) + wp_**2 * (self.q_ref[t] - q)
        a[:, self.lock_adr] = 0.0
        qk, vk = self.qpos[:, self.fol_knee], self.qvel[:, self.fol_knee]
        s1 = self.fol_dcoef[:, 0] + qk * (self.fol_dcoef[:, 1] + qk * (self.fol_dcoef[:, 2] + qk * self.fol_dcoef[:, 3]))
        s2 = self.fol_d2[:, 0] + qk * (self.fol_d2[:, 1] + qk * self.fol_d2[:, 2])
        a[:, self.fol_adr] = s1 * a[:, self.fol_knee] + s2 * vk**2          # followers of the knee move with the knee
        a_ref_p = a[:, self.pa].clone()                                    # acceleration of the reference for the pelvis
        a[:, self.pa] = 0.0
        u = self._mul_m(a)
        e = torch.zeros_like(a)
        cols = []
        for i in self.pa:
            e.zero_(); e[:, i] = 1.0
            cols.append(self._mul_m(e))
        MP = torch.stack(cols, dim=2)                                       # (N, nv, 6): columns of the mass matrix for the pelvis
        free = (rhs - u)[:, self.pa]
        if self.id_root > 0:                                                # pelvis recomputed as well: the force that gives the pelvis the reference acceleration
            extra = (MP[:, self.pa, :] @ a_ref_p.unsqueeze(2)).squeeze(2) - free   # at the current state, beyond the residual by time (0 on the reference)
            self.root_extra = self.id_root * self.root_mask * extra
            free = free + self.root_extra
        aP = torch.linalg.solve(MP[:, self.pa, :], free.unsqueeze(2))
        need = u + (MP @ aP).squeeze(2) - rhs
        need.index_add_(1, self.fol_knee, s1 * need[:, self.fol_adr])        # followers have no actuator: their share goes to the knee
        return need[:, self.ja]

    # ---- forces of frame t for the current state ---------------------------------------------------
    def apply_forces(self, action):
        t = self.t.clamp(max=self.T - 2)                              # a world that already reached the end of the clip (only without auto-reset) keeps the last frame
        a_all = action.clamp(-1.0, 1.0)
        a = a_all[:, :self.nA]
        self.root_policy = a_all[:, self.nA:] * self.root_s * self.root_scale if self.root_action else torch.zeros_like(self.root_force)
        mjw.kinematics(self.mw, self.dw)                              # ankle and foot positions of the current state
        tau = torch.zeros(self.N, len(self.names), device=self.device)
        # pelvis base force: the paired residual by time; with root_action in torque mode the pelvis has no prior, like the joints
        if not (self.root_action and self.action_mode == "torque"):
            tau[:, :6] = self.tau_ff[t, :6]
        if self.action_mode != "id":
            tau[:, :6] = tau[:, :6] + self.root_policy
            tau[:, self.ctrl_idx] = a * self.scale * (self.res_scale if self.action_mode == "residual" else 1.0) + (self.tau_ff[t][:, self.ctrl_idx] if self.action_mode == "residual" else 0.0)
        self.ctrl[:, self.act] = tau
        qk = self.qpos[:, self.fol_knee]                              # knee angle of each follower
        slope = self.fol_dcoef[:, 0] + qk * (self.fol_dcoef[:, 1] + qk * (self.fol_dcoef[:, 2] + qk * self.fol_dcoef[:, 3]))
        f = self.fol[t]
        self.qfrc.zero_()
        self.qfrc.index_add_(1, self.fol_adr, f)
        self.qfrc.index_add_(1, self.fol_knee, -slope * f)
        self.xfrc.zero_()
        for c, b in enumerate(self.bodies):
            F, M = self.FW[t, c], self.MF[t, c]
            if self.sole:                                         # weight of the wrench by time: 1 at the reference foot height, 0 beyond fade[1]
                qw, qx, qy, qz = self.xquat[:, b].unbind(1)
                row = torch.stack([2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)], dim=1)   # vertical row of the foot rotation matrix
                low = self.xpos[:, b, UP:UP + 1] + row @ self.centres[c].T
                lift = low.amin(1) - self.ref_low[t, c]
                x = ((lift.abs() - self.fade[0]) / (self.fade[1] - self.fade[0])).clamp(0.0, 1.0)
                self.gate[:, c] = 1.0 - x * x * (3.0 - 2.0 * x)
                F, M = self.gate[:, c:c + 1] * F, self.gate[:, c:c + 1] * M
            arm = self.xanchor[:, self.AJ[c]] - self.xipos[:, b]
            self.xfrc[:, b, :3] = F
            self.xfrc[:, b, 3:] = M + torch.cross(arm, F, dim=1)
            if self.mocap_pos is not None:
                self.mocap_pos[:, self.mocap_id[c], UP] = self.c_h[t, c]
        if self.margin is not None:
            self.geom_margin[:, self.sph_ids] = self.margin[t]
        if self.action_mode == "id":
            tau[:, self.ctrl_idx] = self._id_torque(t) + a * self.scale * self.res_scale
            tau[:, :6] = tau[:, :6] + self.root_extra + self.root_policy
            self.ctrl[:, self.act] = tau
        self.root_force = tau[:, :6].clone()
        self.tau_res = a * self.scale * (1.0 if self.action_mode == "torque" else self.res_scale)   # what the policy adds on the joints
        self.tau_base = tau[:, self.ctrl_idx] - self.tau_res                                       # the base torque (0 / paired by time / online ID)
        return a, tau[:, self.ctrl_idx]

    def read_grf(self):
        """Ground reaction that the simulation applied in the LAST step, per world and foot, split by where it comes from:
        "time" = the wrench by time (measured minus solver-on-reference, times the weight), "solver" = the contacts of the MuJoCo solver
        (spheres / support point on the planes). Forces in the world frame on the foot, moments about the ankle joint centre of the
        simulated foot. Call right after step(auto_reset=False): the contacts and the kinematics in the data are those of the stepped state."""
        N, dev = self.N, self.device
        F_t, M_t = torch.zeros(N, 2, 3, device=dev), torch.zeros(N, 2, 3, device=dev)
        ank = torch.stack([self.xanchor[:, j] for j in self.AJ], dim=1)                  # (N, foot, 3)
        for c, b in enumerate(self.bodies):
            F_t[:, c] = self.xfrc[:, b, :3]
            M_t[:, c] = self.xfrc[:, b, 3:] - torch.cross(ank[:, c] - self.xipos[:, b], self.xfrc[:, b, :3], dim=1)
        # solver contacts: all slots are evaluated and the unused ones masked, so nothing is copied to the host
        mjw.contact_force(self.mw, self.dw, self._con_ids, True, self._con_out)
        valid = self.con_rng < self.nacon[0]
        geom, world = self.con_geom.long(), self.con_world.long().clamp(0, N - 1)
        f1, f2 = self.foot_geom[geom[:, 0].clamp(0, len(self.foot_geom) - 1)], self.foot_geom[geom[:, 1].clamp(0, len(self.foot_geom) - 1)]
        foot = torch.where(f2 >= 0, f2, f1)
        keep = (valid & (foot >= 0)).unsqueeze(1)
        f = torch.where((f2 >= 0).unsqueeze(1), self.con_out[:, :3], -self.con_out[:, :3])   # the solver force acts on the second geom
        f = torch.where(keep, f, torch.zeros_like(f))
        idx = world * 2 + foot.clamp(min=0)
        mom = torch.cross(torch.where(keep, self.con_pos - ank.reshape(-1, 3)[idx], torch.zeros_like(f)), f, dim=1)
        F_s = torch.zeros(2 * N, 3, device=dev).index_add(0, idx, f).reshape(N, 2, 3)
        M_s = torch.zeros(2 * N, 3, device=dev).index_add(0, idx, mom).reshape(N, 2, 3)
        return dict(F_time=F_t, M_time=M_t, F_solver=F_s, M_solver=M_s, weight=self.gate.clone() if self.sole else torch.ones(N, 2, device=dev), ankle=ank.clone())

    def step(self, action, auto_reset=True):
        t = self.t.clamp(max=self.T - 2)
        a, tau_pol = self.apply_forces(action)
        mjw.step(self.mw, self.dw)
        if self.action_mode == "id":
            self.qc.copy_(self.qfrc_constraint)
            self.fresh[:] = False
        if self.obs_grf:
            g_ = self.read_grf()
            self.grf_F, self.grf_M = g_["F_time"] + g_["F_solver"], g_["M_time"] + g_["M_solver"]
        self.t += 1
        self.steps += 1
        t1 = self.t.clamp(max=self.T - 1)
        q, v = self.qpos[:, self.adr], self.qvel[:, self.adr]
        e_rot = q[:, self.ROT] - self.q_ref[t1][:, self.ROT]
        e_pos = q[:, 3:6] - self.q_ref[t1][:, 3:6]
        e_vel = v[:, 6:] - self.qd_ref[t1][:, 6:]
        bad = ~torch.isfinite(self.qpos).all(1) | (e_rot.abs().amax(1) > self.term_rot) | (e_pos.abs().amax(1) > self.term_pos)
        rew = 0.6 * torch.exp(-2.0 * (e_rot**2).sum(1)) + 0.3 * torch.exp(-40.0 * (e_pos**2).sum(1)) + 0.1 * torch.exp(-0.005 * (e_vel**2).sum(1))
        if self.rate_w:
            rew = rew - self.rate_w * ((action - self.a_prev)**2).sum(1) * self.has_prev
        if self.root_w:                                               # the pelvis force does not exist physically: penalize all of it (base + policy)
            rew = rew - self.root_w * ((self.root_force / self.root_norm)**2).sum(1)
        rew = torch.where(bad, torch.zeros_like(rew), torch.nan_to_num(rew))
        self.a_prev, self.has_prev = action.clone(), torch.ones_like(self.has_prev)
        trunc = ~bad & ((self.t >= self.T - 1) | (self.steps >= self.horizon))
        info = dict(t=t1.clone(), err_rot_deg=torch.rad2deg(e_rot.abs().amax(1)), tau_policy=tau_pol, tau_data=self.tau_ff[t][:, self.ctrl_idx], time_outs=trunc, root_force=self.root_force, root_policy=self.root_policy, tau_base=self.tau_base, tau_res=self.tau_res)
        done = bad | trunc
        if auto_reset:
            self.reset_idx(torch.nonzero(done).flatten())
        return self.obs(), rew, bad, trunc, info
