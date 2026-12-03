"""Consistency checks of the Warp environment against the CPU environment (run once per machine / after any change).

1) observation: same state -> same observation vector as the CPU environment
2) one step from every reference frame with the paired torques: next state, reward and termination vs the CPU environment
3) exactness on the reference: where one step with the paired torques lands relative to the next reference frame
4) batch: worlds at different frames, in shuffled order and duplicated, give the same result as a small batch
5) closed loop: the same action sequence in both environments, state difference over time
6) speed

usage: python scripts/check_env.py <model.xml> <clip.npz> [--device cuda:0] [--ground contact|none]
"""
import argparse
import time

import numpy as np
import torch

from rajagopal_forcebody.contact_env import FBContactEnv
from rajagopal_forcebody.env import FBTrackEnv
from rajagopal_forcebody_gpu.env import FBWarpEnv

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("clip")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--ground", default="contact", choices=["contact", "none"])
ap.add_argument("--bench_envs", type=int, default=4096)
args = ap.parse_args()
dev = torch.device(args.device)


def cpu_env(mode):
    kw = dict(action_mode=mode, rsi=False, horizon=10**9)
    return FBContactEnv(args.xml, args.clip, **kw) if args.ground == "contact" else FBTrackEnv(args.xml, args.clip, **kw)


c_res = cpu_env("residual")
T, dt, nA = c_res.T, c_res.dt, c_res.action_space.shape[0]
frames = np.arange(0, T - 1)
N = len(frames)
ROT = c_res.ROT
deg = lambda x: float(np.degrees(np.abs(x).max()))
print(f"device {args.device}, ground {args.ground}; clip {T} frames, {dt*1e3:.0f} ms; MuJoCo Warp computes in single precision, so differences near 1e-4 deg per step are round-off")

g = FBWarpEnv(args.xml, args.clip, N, device=args.device, ground=args.ground, action_mode="residual", rsi=False, horizon=10**9)
g.reset_idx(torch.arange(N, device=dev), torch.as_tensor(frames, device=dev))
if args.ground == "contact":
    print(f"[0] contact of the CPU project: solref {np.round(g.contact_par['solref'], 4).tolist()}, solimp {np.round(g.contact_par['solimp'], 4).tolist()}; loaded frames on which the contact does not engage on the reference: {g.n_unengaged}")
    if g.n_unengaged:
        print("    WARNING: this is the old contact (impedance 0.9 from the first touch). Update src/rajagopal_forcebody/contact_env.py of the CPU project: on these frames the plane sits exactly at the edge of a force jump and single precision lands on either side")

# 1) observation
ob_c = []
for t in frames:
    c_res.reset(options={"t0": int(t)})
    ob_c.append(c_res._obs())
d_ob = np.abs(g.obs().cpu().numpy() - np.array(ob_c)).max()
print(f"[1] observation ({g.num_obs} values) on all {N} reference frames: largest difference {d_ob:.1e}")

# 2) + 3) one step with the paired torques
Z = np.zeros(nA)
q_c, v_c, r_c, bad_c = [], [], [], []
for t in frames:
    c_res.reset(options={"t0": int(t)})
    _, r, term, trunc, _ = c_res.step(Z)
    q_c.append(c_res.d.qpos[c_res.adr].copy()); v_c.append(c_res.d.qvel[c_res.adr].copy()); r_c.append(r); bad_c.append(term)
q_c, v_c = np.array(q_c), np.array(v_c)
_, r_g, bad_g, _, _ = g.step(torch.zeros(N, nA, device=dev), auto_reset=False)
q_g, v_g = g.qpos[:, g.adr].cpu().numpy(), g.qvel[:, g.adr].cpu().numpy()
print(f"[2] one step from every frame, Warp minus CPU: joint / pelvis angles {deg((q_g - q_c)[:, ROT]):.1e} deg, pelvis position {np.abs((q_g - q_c)[:, 3:6]).max()*1e3:.1e} mm, velocities {np.abs(v_g - v_c).max():.1e}, reward {np.abs(r_g.cpu().numpy() - np.array(r_c)).max():.1e}, termination flags equal: {bool((bad_g.cpu().numpy() == np.array(bad_c)).all())}")
ref_next = c_res.q_ref[frames + 1]
print(f"[3] one step with the paired torques, distance to the next reference frame: Warp {deg((q_g - ref_next)[:, ROT]):.1e} deg / {np.abs((q_g - ref_next)[:, 3:6]).max()*1e3:.1e} mm, CPU {deg((q_c - ref_next)[:, ROT]):.1e} deg / {np.abs((q_c - ref_next)[:, 3:6]).max()*1e3:.1e} mm")

# 4) batch: shuffled + duplicated worlds vs a small batch
rng = np.random.default_rng(0)
perm = rng.permutation(N)
g.reset_idx(torch.arange(N, device=dev), torch.as_tensor(frames[perm], device=dev))
g.step(torch.zeros(N, nA, device=dev), auto_reset=False)
d_perm = deg(g.qpos[:, g.adr].cpu().numpy()[:, ROT] - q_g[perm][:, ROT])
sub = rng.choice(N, 6, replace=False)
gs = FBWarpEnv(args.xml, args.clip, 6, device=args.device, ground=args.ground, action_mode="residual", rsi=False, horizon=10**9)
gs.reset_idx(torch.arange(6, device=dev), torch.as_tensor(frames[sub], device=dev))
gs.step(torch.zeros(6, nA, device=dev), auto_reset=False)
d_small = deg(gs.qpos[:, gs.adr].cpu().numpy()[:, ROT] - q_g[sub][:, ROT])
print(f"[4] batch: shuffled worlds vs ordered {d_perm:.1e} deg; batch of 6 vs batch of {N} {d_small:.1e} deg")

# 5) closed loop with the same actions (paired torques + a small random residual), several start frames
c_tq = c_res
starts = [0, 150, 300, 450, 600]
K = 25
acts = rng.normal(0.0, 0.003, (K, len(starts), nA)).clip(-1, 1)
gt = FBWarpEnv(args.xml, args.clip, len(starts), device=args.device, ground=args.ground, action_mode="residual", rsi=False, horizon=10**9)
gt.reset_idx(torch.arange(len(starts), device=dev), torch.as_tensor(starts, device=dev))
traj_g = []
for k in range(K):
    gt.step(torch.as_tensor(acts[k], dtype=torch.float32, device=dev), auto_reset=False)
    traj_g.append(gt.qpos[:, gt.adr].cpu().numpy().copy())
traj_g = np.array(traj_g)
diff, move = np.zeros(K), np.zeros(K)
for j, s in enumerate(starts):
    c_tq.reset(options={"t0": s})
    for k in range(K):
        c_tq.step(acts[k, j])
        qc = c_tq.d.qpos[c_tq.adr]
        if np.all(np.isfinite(qc)) and np.all(np.isfinite(traj_g[k, j])):
            diff[k] = max(diff[k], deg((traj_g[k, j] - qc)[ROT])); move[k] = max(move[k], deg((qc - c_tq.q_ref[s + k + 1])[ROT]))
print(f"[5] closed loop, paired torques + random residual (same sequence in both), largest angle difference Warp minus CPU after N steps | how far the motion itself is from the reference")
print("     " + "   ".join(f"N={k+1}: {diff[k]:.1e} | {move[k]:.1f} deg" for k in (0, 4, 9, 14, 24)))

# 6) speed
nb = args.bench_envs
gb = FBWarpEnv(args.xml, args.clip, nb, device=args.device, ground=args.ground, action_mode="torque")
a = torch.zeros(nb, nA, device=dev)
for _ in range(5):
    gb.step(a)
if dev.type == "cuda":
    torch.cuda.synchronize()
t0 = time.time()
for _ in range(50):
    gb.step(a)
if dev.type == "cuda":
    torch.cuda.synchronize()
el = (time.time() - t0) / 50
print(f"[6] speed: {nb} worlds, {el*1e3:.1f} ms per vector step -> {nb / el:,.0f} environment steps per second")
