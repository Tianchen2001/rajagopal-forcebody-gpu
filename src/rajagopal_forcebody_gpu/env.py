"""Batched tracking environment on MuJoCo Warp, same physics and task definition as the CPU environment of rajagopal_forcebody.

Everything that was validated on the CPU is taken from there and only moved to the device: the exported clip (reference,
paired torques, pelvis residual, knee preload, foot wrench at the ankle) and, with ground="contact", the calibration of
FBContactEnv (plane height per frame, what the contact carries on the reference). Per step, for every world:
  1. kinematics of the current state (ankle position for the foot wrench),
  2. forces of frame t: pelvis residual + policy torque in ctrl, knee preload in qfrc_applied (slope at the current knee angle),
     foot wrench by time on the foot body, plane heights of frame t through mocap_pos,
  3. one MuJoCo Warp step (Euler, 10 ms), then reward / termination / observation exactly as in the CPU environment.
Action modes: "torque" (action * scale) and "residual" (paired torque + action * scale). The PD-target mode of the CPU
environment is not ported (it needs the reduced mass matrix per world).
"""
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from rajagopal_forcebody.contact_env import OFF, FBContactEnv
from rajagopal_forcebody.env import FBTrackEnv

from .model import UP, build_model


class FBWarpEnv:
    def __init__(self, xml, clip, num_envs, device="cuda:0", ground="contact", action_mode="torque", tc=0.02, rho=0.9, rate_w=0.0, obs_last_action=True,
                 term_rot=1.0, term_pos=0.5, horizon=500, rsi=True, future=None, seed=0):
        wp.config.quiet = True
        self.N, self.device, self.ground, self.action_mode = num_envs, torch.device(device), ground, action_mode
        self.wp_device = wp.get_device(device)
        kw = dict(action_mode="residual", rsi=False, horizon=10**9)
        if future is not None:
            kw["future"] = future
        cpu = FBContactEnv(xml, clip, tc=tc, rho=rho, **kw) if ground == "contact" else FBTrackEnv(xml, clip, **kw)
        if ground == "contact":
            assert cpu.point == "ankle" and all(np.ptp(cpu.c_loc[cpu.c_on[:, c], c], axis=0).max() < 1e-9 for c in range(2)), "the contact point must be fixed in the foot (ankle joint centre)"
        self.cpu = cpu                                              # kept for the consistency checks
        z = np.load(clip, allow_pickle=False)
        self.names, self.T, self.dt = cpu.names, cpu.T, cpu.dt
        par = None
        if ground == "contact":                                   # contact parameters are read from the CPU model, so the two can never disagree
            gc = cpu.gp[0]
            par = dict(solref=cpu.m.geom_solref[gc], solimp=cpu.m.geom_solimp[gc], friction=cpu.m.geom_friction[gc], condim=cpu.m.geom_condim[gc], radius=cpu.m.geom_size[gc, 0])
            self.contact_par = par
            self.n_unengaged = int((cpu.c_on & (cpu.c_f[..., UP] < 0.5 * rho * cpu.FW[:, :, UP].T)).sum())    # loaded frames on which the calibrated contact carries (almost) nothing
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
        with wp.ScopedDevice(self.wp_device):
            self.mw = mjw.put_model(m)
            self.dw = mjw.make_data(m, nworld=num_envs, nconmax=8, njmax=m.neq + 16)
        v = lambda name: wp.to_torch(getattr(self.dw, name))          # zero-copy views of the Warp arrays
        self.qpos, self.qvel, self.ctrl, self.qfrc, self.xfrc = v("qpos"), v("qvel"), v("ctrl"), v("qfrc_applied"), v("xfrc_applied")
        self.xanchor, self.xipos, self.warm = v("xanchor"), v("xipos"), v("qacc_warmstart")
        self.mocap_pos = v("mocap_pos") if ground == "contact" else None
        self.rate_w, self.obs_last_action = rate_w, obs_last_action
        self.term_rot, self.term_pos, self.horizon, self.rsi, self.future = term_rot, term_pos, horizon, rsi, tuple(cpu.future)
        self.num_actions = len(cpu.ctrl_idx)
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

    def obs(self):
        q, v = self.qpos[:, self.adr], self.qvel[:, self.adr]
        t = self.t.clamp(max=self.T - 1)
        parts = [q[:, 6:], q[:, 0:3], q[:, 3 + UP: 4 + UP], 0.1 * v[:, 6:], v[:, 0:6]]
        for k in self.future:
            tk = (t + k).clamp(max=self.T - 1)
            parts += [self.q_ref[tk] - q, 0.1 * self.qd_ref[tk][:, 6:]]
        if self.obs_last_action:
            parts.append(self.a_prev)
        return torch.cat(parts, dim=1)

    # ---- forces of frame t for the current state ---------------------------------------------------
    def apply_forces(self, action):
        t = self.t.clamp(max=self.T - 2)                              # a world that already reached the end of the clip (only without auto-reset) keeps the last frame
        a = action.clamp(-1.0, 1.0)
        mjw.kinematics(self.mw, self.dw)                              # ankle and foot positions of the current state
        tau = torch.zeros(self.N, len(self.names), device=self.device)
        tau[:, :6] = self.tau_ff[t, :6]
        tau[:, self.ctrl_idx] = a * self.scale + (self.tau_ff[t][:, self.ctrl_idx] if self.action_mode == "residual" else 0.0)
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
            arm = self.xanchor[:, self.AJ[c]] - self.xipos[:, b]
            self.xfrc[:, b, :3] = F
            self.xfrc[:, b, 3:] = M + torch.cross(arm, F, dim=1)
            if self.mocap_pos is not None:
                self.mocap_pos[:, self.mocap_id[c], UP] = self.c_h[t, c]
        return a, tau[:, self.ctrl_idx]

    def step(self, action, auto_reset=True):
        t = self.t.clamp(max=self.T - 2)
        a, tau_pol = self.apply_forces(action)
        mjw.step(self.mw, self.dw)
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
        rew = torch.where(bad, torch.zeros_like(rew), torch.nan_to_num(rew))
        self.a_prev, self.has_prev = action.clone(), torch.ones_like(self.has_prev)
        trunc = ~bad & ((self.t >= self.T - 1) | (self.steps >= self.horizon))
        info = dict(t=t1.clone(), err_rot_deg=torch.rad2deg(e_rot.abs().amax(1)), tau_policy=tau_pol, tau_data=self.tau_ff[t][:, self.ctrl_idx], time_outs=trunc)
        done = bad | trunc
        if auto_reset:
            self.reset_idx(torch.nonzero(done).flatten())
        return self.obs(), rew, bad, trunc, info
