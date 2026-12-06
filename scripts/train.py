"""PPO (rsl-rl) on the Warp tracking environment, and evaluation of a trained policy.

train: python scripts/train.py <model.xml> <clip.npz> --name NAME [--num_envs 4096] [--iters 3000] [--ground contact|none] [--action_mode torque|residual] [--device cuda:0]
eval:  python scripts/train.py <model.xml> <clip.npz> --name NAME --eval
       deterministic policy started on the reference at several frames; same table and eval.npz / render.npz as the CPU project
       (plot_policy_torques.py and render_clip.py of rajagopal_forcebody read them).
"""
import argparse
import json
import os

import numpy as np
import torch

from rajagopal_forcebody_gpu.env import FBWarpEnv
from rajagopal_forcebody_gpu.rsl import RslVecEnv

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("clip")
ap.add_argument("--name", required=True)
ap.add_argument("--out", default="out")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=3000, help="PPO iterations; one iteration collects num_envs * steps_per_env environment steps")
ap.add_argument("--steps_per_env", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ground", default="contact", choices=["contact", "support", "flat", "spheres", "none"], help="contact: ankle support only (the runs so far); support: ankle support + flat ground with spheres away from the data; flat: fixed flat ground with spheres, data wrench fading; spheres: spheres fitted to the data")
ap.add_argument("--action_mode", default="torque", choices=["torque", "residual", "id"], help="torque: action * scale; residual: paired torque by time + action * scale * res_scale; id: inverse dynamics at the current state (measured constraint force, PD back to the reference) + action * scale * res_scale")
ap.add_argument("--res_scale", type=float, default=1.0, help="residual and id modes: the action is scaled by this on top of the joint scale")
ap.add_argument("--id_root", type=float, default=0.0, help="id mode: 0 = the pelvis only gets the residual by time (paired); 1 = the pelvis force is recomputed at the current state too, so that the pelvis gets the acceleration of the reference; between = blend")
ap.add_argument("--id_root_no_up", action="store_true", help="with --id_root: do not recompute the vertical pelvis force (along gravity the pelvis keeps only the residual by time), so the body weight has to be carried by the ground; the other five components are recomputed as before")
ap.add_argument("--root_action", action="store_true", help="the pelvis is an actuated dof: 6 more actions (3 moments, 3 forces) added to the pelvis base force (torque: no base; residual: paired residual by time; id: by time, or recomputed with --id_root)")
ap.add_argument("--root_scale", type=float, default=1.0, help="pelvis action scale, as a multiple of 1.5 x the largest paired pelvis residual of each component")
ap.add_argument("--root_w", type=float, default=0.0, help="reward penalty on the total pelvis force: root_w * sum((force / body weight)^2 + (moment / (body weight x 1 m))^2)")
ap.add_argument("--zero_init", action="store_true", help="start with a policy whose mean action is exactly zero (last layer of the actor set to zero): with residual / id the first rollouts are then the base controller plus exploration noise")
ap.add_argument("--id_wn", type=float, default=0.0, help="id mode: frequency [Hz] of an optional PD that leads the joints back to the reference; 0 (default) = no feedback in the base torque, the joints get the acceleration of the reference")
ap.add_argument("--obs_grf", action="store_true", help="add the ground wrench to the observation: per foot the force and the moment about the ankle that the simulation gave in the last step, and the measured ones of the current frame (24 values, in body weight and body weight x 0.1 m)")
ap.add_argument("--tc", type=float, default=0.02)
ap.add_argument("--rho", type=float, default=0.9)
ap.add_argument("--rate_w", type=float, default=0.0, help="weight of the action-rate penalty (sum over joints of the squared action change)")
ap.add_argument("--no_last_action", action="store_true")
ap.add_argument("--term_rot", type=float, default=1.0)
ap.add_argument("--term_pos", type=float, default=0.5)
ap.add_argument("--horizon", type=int, default=500)
ap.add_argument("--future", type=int, nargs="+", default=[1, 5, 10], help="reference frames ahead given in the observation; `--future 1` gives the next frame only")
ap.add_argument("--init_std", type=float, default=0.135, help="initial standard deviation of the action noise (0.135 = exp(-2), as in the CPU runs)")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--schedule", default="adaptive", choices=["adaptive", "fixed"])
ap.add_argument("--entropy", type=float, default=0.0)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--mini_batches", type=int, default=4)
ap.add_argument("--save_interval", type=int, default=100)
ap.add_argument("--wandb", default=None, metavar="PROJECT", help="also log to Weights and Biases under this project (run name = --name); needs `uv add wandb` and `wandb login` once. The account or team is taken from the environment variable WANDB_USERNAME if set, else from the login")
ap.add_argument("--resume", action="store_true", help="continue the run --name for another --iters iterations")
ap.add_argument("--eval", action="store_true")
ap.add_argument("--offset_cm", type=float, nargs="+", default=None, metavar="X Y Z", help="with --eval: start the whole body shifted from the reference by these offsets in cm, as triples (x forward, y up, z lateral), one world per triple, and report how far the policy walks; the run without offset is added as the first row")
ap.add_argument("--offset_t0", type=int, default=0, help="start frame of the offset test")
ap.add_argument("--offset_term_pos", type=float, default=2.0, help="pelvis position error [m] at which a world of the offset test counts as failed (training used --term_pos)")
ap.add_argument("--eval_gain", type=float, default=1.0, help="with --eval: the policy output is multiplied by this in the recorded rollout (0 = the base controller alone); the outputs get the suffix _gain<G>")
ap.add_argument("--ckpt", type=int, default=None, help="with --eval: evaluate model_<CKPT>.pt instead of the latest one; the outputs are then eval_<CKPT>.npz and render_<CKPT>.npz")
args = ap.parse_args()
run = os.path.join(args.out, args.name)
os.makedirs(run, exist_ok=True)
ENV_KEYS = ("ground", "action_mode", "tc", "rho", "rate_w", "no_last_action", "term_rot", "term_pos", "horizon", "future", "res_scale", "id_wn", "id_root", "id_root_no_up", "root_action", "root_scale", "root_w", "obs_grf")
if args.eval or args.resume:                        # environment settings come from the run folder
    saved = json.load(open(os.path.join(run, "args.json")))
    for k in ENV_KEYS:
        setattr(args, k, saved.get(k, getattr(args, k)) if k != "future" else saved.get(k, [1, 5, 10]))   # runs made before --future existed used 1, 5, 10
torch.manual_seed(args.seed)


def make_env(n, **over):
    kw = dict(device=args.device, ground=args.ground, action_mode=args.action_mode, tc=args.tc, rho=args.rho, rate_w=args.rate_w, obs_last_action=not args.no_last_action,
              term_rot=args.term_rot, term_pos=args.term_pos, horizon=args.horizon, future=tuple(args.future), seed=args.seed, res_scale=args.res_scale, id_wn=args.id_wn, id_root=args.id_root, id_root_up=not args.id_root_no_up, root_action=args.root_action, root_scale=args.root_scale, root_w=args.root_w, obs_grf=args.obs_grf)
    kw.update(over)
    return FBWarpEnv(args.xml, args.clip, n, **kw)


model_cfg = dict(class_name="MLPModel", hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
train_cfg = dict(
    num_steps_per_env=args.steps_per_env, save_interval=args.save_interval, run_name=args.name,
    logger=dict(class_name="WandbLogWriter", project_name=args.wandb) if (args.wandb and not args.eval) else "tensorboard",
    obs_groups=dict(actor=["policy"], critic=["policy"]),
    algorithm=dict(class_name="PPO", num_learning_epochs=args.epochs, num_mini_batches=args.mini_batches, clip_param=0.2, gamma=0.99, lam=0.95, value_loss_coef=1.0,
                   entropy_coef=args.entropy, learning_rate=args.lr, max_grad_norm=1.0, use_clipped_value_loss=True, schedule=args.schedule, desired_kl=0.01),
    actor=dict(model_cfg, distribution_cfg=dict(class_name="GaussianDistribution", init_std=args.init_std, std_type="log")),
    critic=dict(model_cfg),
)
from rsl_rl.runners import OnPolicyRunner


def latest():
    ck = [f for f in os.listdir(run) if f.startswith("model_") and f.endswith(".pt")]
    return os.path.join(run, max(ck, key=lambda f: int(f[6:-3]))) if ck else None


if not args.eval:
    env = make_env(args.num_envs)
    if not args.resume:
        json.dump(vars(args), open(os.path.join(run, "args.json"), "w"), indent=1)
    runner = OnPolicyRunner(RslVecEnv(env, cfg=vars(args)), train_cfg, log_dir=run, device=args.device)
    if args.zero_init and not args.resume:
        last = [mod for mod in runner.alg.actor.modules() if isinstance(mod, torch.nn.Linear) and mod.out_features == env.num_actions][-1]
        torch.nn.init.zeros_(last.weight); torch.nn.init.zeros_(last.bias)
        print("actor: last layer set to zero (mean action 0 at the start)")
    if args.resume:
        runner.load(latest())
        print(f"resumed from {latest()}")
    print(f"run {run}: {args.num_envs} worlds on {args.device}, {env.num_obs} observations, {env.num_actions} actions, action mode {args.action_mode}, ground {args.ground}; "
          f"{args.num_envs * args.steps_per_env:,} steps per iteration, {args.iters} iterations = {args.num_envs * args.steps_per_env * args.iters:.2e} steps")
    print("  watch 'Mean episode length' (steps of 10 ms survived, at most the horizon) and 'Mean reward'")
    runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=False)       # saves model_<iteration>.pt every save_interval and at the end
elif args.offset_cm is not None:
    # ---- offset test: same policy, body started away from the reference ------------------------------------------
    assert len(args.offset_cm) % 3 == 0, "--offset_cm takes triples: x y z [cm]"
    off = np.vstack([np.zeros((1, 3)), np.array(args.offset_cm, dtype=float).reshape(-1, 3) / 100.0])
    n, t0 = len(off), args.offset_t0
    env = make_env(n, rsi=False, horizon=10**9, term_pos=args.offset_term_pos)
    runner = OnPolicyRunner(RslVecEnv(env, cfg=vars(args)), train_cfg, log_dir=None, device=args.device)
    ck_file = latest() if args.ckpt is None else os.path.join(run, f"model_{args.ckpt}.pt")
    runner.load(ck_file)
    policy = runner.get_inference_policy(device=args.device)
    dev = env.device
    env.reset_idx(torch.arange(n, device=dev), torch.full((n,), t0, dtype=torch.long, device=dev))
    env.qpos[:, env.adr[3:6]] += torch.as_tensor(off, dtype=torch.float32, device=dev)      # whole body shifted, everything else on the reference
    names, C = env.names, env.cpu.ctrl_idx
    leg = [j for j, i in enumerate(C) if names[i].split("_")[0] in ("hip", "knee", "ankle")]
    active = torch.ones(n, dtype=torch.bool, device=dev)
    surv = np.zeros(n, dtype=int)
    Q, TP, TD, ER = [], [], [], []
    from tensordict import TensorDict

    with torch.no_grad():
        for k in range(env.T):
            a = policy(TensorDict({"policy": env.obs()}, batch_size=[n]))
            _, _, bad, trunc, info = env.step(a, auto_reset=False)
            Q.append(env.qpos[:, env.adr].cpu().numpy().copy()); TP.append(info["tau_policy"].cpu().numpy().copy()); TD.append(info["tau_data"].cpu().numpy().copy()); ER.append(info["err_rot_deg"].cpu().numpy().copy())
            surv += (active & ~bad).cpu().numpy()
            active &= ~(bad | trunc)
            if not active.any():
                break
    Q, TP, TD, ER = (np.array(x) for x in (Q, TP, TD, ER))
    q_ref, dt, full = env.cpu.q_ref, env.dt, env.T - 1 - t0
    zc = np.load(args.clip, allow_pickle=False)
    MARK = (0.5, 1.0, 2.0, 4.0)
    print(f"offset test: deterministic policy from {ck_file}, ground {args.ground}, start frame {t0}; whole body shifted at the start (x forward, y up, z lateral)")
    print(f"  a world fails at a joint error of {args.term_rot} rad or a pelvis position error of {args.offset_term_pos} m (training: {args.term_pos} m)")
    print("  pelvis position error = simulated minus reference [cm], so a value that goes to 0 means the policy walks back to the reference path")
    print(f"  {'offset x y z [cm]':>20} | {'walked':>13} | joint error mean / max [deg] | " + " | ".join(f"pelvis error at {x:g} s" for x in MARK) + " | at the end          | leg torque - paired rms [N m]")
    for j in range(n):
        L = surv[j]
        e = (Q[:L, j, 3:6] - q_ref[t0 + 1: t0 + 1 + L, 3:6]) * 100.0
        cell = lambda k: f"{e[k, 0]:+6.1f} {e[k, 1]:+6.1f} {e[k, 2]:+6.1f}" if 0 <= k < L else f"{'-':>20}"
        d = (TP[:L, j] - TD[:L, j])[:, leg]
        print(f"  {off[j, 0]*100:+6.1f} {off[j, 1]*100:+6.1f} {off[j, 2]*100:+6.1f} | {L * dt:5.2f} of {full * dt:4.2f} s | {ER[:L, j].mean() if L else np.nan:11.2f} / {ER[:L, j].max() if L else np.nan:6.2f}       | "
              + " | ".join(cell(int(round(x / dt)) - 1) for x in MARK) + f" | {cell(L - 1)} | {np.sqrt((d**2).mean()) if L else np.nan:8.1f}")
        q_pol = q_ref.copy()
        q_pol[t0] = q_ref[t0]; q_pol[t0, 3:6] += off[j]
        q_pol[t0 + 1: t0 + 1 + L] = Q[:L, j]
        tag = "_".join(f"{c}{v*100:+.0f}" for c, v in zip("xyz", off[j]))
        np.savez(os.path.join(run, f"render_offset_{tag}.npz"), frame0=zc["frame0"], frame1=zc["frame1"], q_ref=q_ref, cop_ref=zc["cop_ref"], q_wn0=q_pol)
    print(f"  wrote {run}/render_offset_<offset>.npz for every row (render_clip.py --wn 0 of the CPU project; frames before the start and after a failure show the reference)")
else:
    starts = [s for s in range(0, 10**6, 100)]
    env = make_env(1, rsi=False, horizon=10**9)
    starts = [s for s in starts if s < env.T - 100]
    env = make_env(len(starts), rsi=False, horizon=10**9, cpu=env.cpu)
    runner = OnPolicyRunner(RslVecEnv(env, cfg=vars(args)), train_cfg, log_dir=None, device=args.device)
    ck_file = latest() if args.ckpt is None else os.path.join(run, f"model_{args.ckpt}.pt")
    sfx = ("" if args.ckpt is None else f"_{args.ckpt}") + ("" if args.eval_gain == 1.0 else f"_gain{args.eval_gain:g}")
    runner.load(ck_file)
    policy = runner.get_inference_policy(device=args.device)
    dev, n = env.device, len(starts)
    env.reset_idx(torch.arange(n, device=dev), torch.as_tensor(starts, device=dev))
    names, C = env.names, env.cpu.ctrl_idx
    leg = [j for j, i in enumerate(C) if names[i].split("_")[0] in ("hip", "knee", "ankle")]
    active = torch.ones(n, dtype=torch.bool, device=dev)       # still running: not terminated and not at the end of the clip
    surv = np.zeros(n, dtype=int)
    Q, TP, TD, ER, ACT, RX, TB, TR, GR, GW = [], [], [], [], [], [], [], [], [], []
    obs = RslVecEnv(env).get_observations()
    from tensordict import TensorDict

    with torch.no_grad():
        for k in range(env.T):
            a = policy(TensorDict({"policy": env.obs()}, batch_size=[n]))
            tb = env.t.clamp(max=env.T - 2).clone()                    # frame whose forces this step applies
            a = args.eval_gain * a.clamp(-1, 1)
            _, _, bad, trunc, info = env.step(a, auto_reset=False)
            g_ = env.read_grf()
            GR.append(np.stack([x.cpu().numpy() for x in (g_["F_time"], g_["F_solver"], env.F_meas[tb], g_["M_time"], g_["M_solver"], env.M_meas[tb], g_["ankle"])]))
            GW.append(g_["weight"].cpu().numpy().copy())
            Q.append(env.qpos[:, env.adr].cpu().numpy().copy()); TP.append(info["tau_policy"].cpu().numpy().copy()); TD.append(info["tau_data"].cpu().numpy().copy())
            ER.append(info["err_rot_deg"].cpu().numpy().copy()); ACT.append(a.clamp(-1, 1).cpu().numpy().copy()); RX.append(np.stack([env.root_force.cpu().numpy(), env.root_policy.cpu().numpy()]))
            TB.append(info["tau_base"].cpu().numpy().copy()); TR.append(info["tau_res"].cpu().numpy().copy())
            surv += (active & ~bad).cpu().numpy()
            active &= ~(bad | trunc)
            if not active.any():
                break
    Q, TP, TD, ER, ACT, RX, TB, TR, GR, GW = (np.array(x) for x in (Q, TP, TD, ER, ACT, RX, TB, TR, GR, GW))
    q_ref = env.cpu.q_ref
    if args.eval_gain != 1.0:
        print(f"NOTE: policy output multiplied by {args.eval_gain:g} in this rollout")
    print(f"deterministic policy from {ck_file}, started on the reference at several frames (termination: {args.term_rot} rad / {args.term_pos} m)")
    for j, s in enumerate(starts):
        L = surv[j]
        e, d = ER[:L, j], (TP[:L, j] - TD[:L, j])[:, leg]
        print(f"  start frame {s:3d}: survived {L * env.dt:5.2f} s of {(env.T - 1 - s) * env.dt:.2f} s, largest joint error mean {e.mean() if L else np.nan:.2f} deg / max {e.max() if L else np.nan:.2f} deg, "
              f"leg torque minus paired torque rms {np.sqrt((d**2).mean()) if L else np.nan:.1f} N m (paired rms {np.sqrt((TD[:L, j][:, leg]**2).mean()) if L else np.nan:.1f})")
    if getattr(args, "id_root", 0.0) > 0 or getattr(args, "root_action", False):
        r_ = lambda x: float(np.sqrt((x**2).mean())) if x.size else float("nan")
        print(f"  force on the pelvis (does not exist physically; the paired residual of the data is {r_(env.cpu.tau_ff[:, 3:6]):.1f} N / {r_(env.cpu.tau_ff[:, :3]):.1f} N m rms):")
        print("    start frame | total: rms force [N] / rms moment [N m] / largest force [N] | of which asked by the policy: rms force [N] / rms moment [N m]")
        for j, s_ in enumerate(starts):
            if surv[j] > 0:
                tot, pol = RX[:surv[j], 0, j], RX[:surv[j], 1, j]
                print(f"    {s_:11d} | {r_(tot[:, 3:]):6.1f} / {r_(tot[:, :3]):6.1f} / {np.abs(tot[:, 3:]).max():6.0f} | {r_(pol[:, 3:]):6.1f} / {r_(pol[:, :3]):6.1f}")
    # ---- ground reaction of the rollout against the measured one (GR: step, [by time, solver, measured], world, foot, xyz)
    bw = float(env.cpu.bw)
    r_ = lambda x: float(np.sqrt((x**2).mean())) if x.size else float("nan")
    print(f"  ground reaction of the rollout against the measured one, both feet, body weight {bw:.0f} N (x forward, y up, z lateral):")
    print("    a foot is 'loaded' when the measured vertical force is above 5% of body weight; weight = share of the wrench by time that is still applied (1 on the reference)")
    print("    start frame | error rms, loaded frames: up / forward / lateral [% BW] | largest error up [% BW] | unloaded frames: simulated force rms up [% BW] | weight, loaded: mean / share of frames below 0.5 | carried by the solver contacts [% of simulated up]")
    for j, s_ in enumerate(starts):
        Lj = surv[j]
        if Lj < 2:
            continue
        sim, meas, w_ = GR[:Lj, 0, j] + GR[:Lj, 1, j], GR[:Lj, 2, j], GW[:Lj, j]
        on = meas[..., 1] > 0.05 * bw
        e = (sim - meas)[on] / bw * 100
        print(f"    {s_:11d} | {r_(e[:, 1]):6.1f} / {r_(e[:, 0]):5.1f} / {r_(e[:, 2]):5.1f} | {np.abs(e[:, 1]).max():6.1f} | {r_(sim[~on][:, 1]) / bw * 100:6.1f} | {w_[on].mean():5.2f} / {np.mean(w_[on] < 0.5):6.1%} | {GR[:Lj, 1, j][on][:, 1].sum() / max(sim[on][:, 1].sum(), 1e-9):6.1%}")
    if surv[0] > 1:
        tot0 = RX[:surv[0], 0, 0]
        print("  pelvis force by component, start frame 0 (moments tilt / list / rotation [N m], forces forward / up / lateral [N]): rms " + " ".join(f"{np.sqrt((tot0[:, i]**2).mean()):7.1f}" for i in range(6))
              + " | mean " + " ".join(f"{tot0[:, i].mean():+7.1f}" for i in range(6)) + " | data, rms " + " ".join(f"{np.sqrt((env.cpu.tau_ff[:-1, i]**2).mean()):7.1f}" for i in range(6)))
    L = surv[0]
    if L > 1:
        dF = (GR[:L, 0, 0] + GR[:L, 1, 0] - GR[:L, 2, 0]).sum(1)          # simulated minus measured, both feet together
        rf = RX[:L, 0, 0][:, 3:6] - env.cpu.tau_ff[:L, 3:6]               # pelvis force beyond the paired residual of the data
        print(f"    start frame 0, sum over both feet: simulated minus measured ground force rms {r_(dF):.1f} N; pelvis force beyond the data residual rms {r_(rf):.1f} N; the two added rms {r_(dF + rf):.1f} N (small = the pelvis force replaces the missing ground force)")
    if L > 1:
        qs = np.concatenate([q_ref[:1], Q[:L, 0]])
        UPI = 4
        print("    drift of the pelvis over time [cm] (x forward, y up, z lateral), start frame 0")
        for tt in range(0, L, 100):
            dd = (qs[tt, 3:6] - q_ref[tt, 3:6]) * 100
            print(f"      t = {tt * env.dt:4.1f} s   {dd[0]:+6.2f} {dd[1]:+6.2f} {dd[2]:+6.2f}")
        print("    per joint (start frame 0): tracking error rms [deg] | torque rms, policy vs paired [N m] | frame-to-frame torque change rms, policy vs paired [N m]")
        for jj, i in enumerate(C):
            er = np.degrees(qs[1:, i] - q_ref[1:L + 1, i])
            print(f"      {names[i]:18s} {np.sqrt((er**2).mean()):6.2f} | {np.sqrt((TP[:L, 0, jj]**2).mean()):8.1f} {np.sqrt((TD[:L, 0, jj]**2).mean()):7.1f} | {np.sqrt((np.diff(TP[:L, 0, jj])**2).mean()):8.1f} {np.sqrt((np.diff(TD[:L, 0, jj])**2).mean()):7.1f}")
        if args.action_mode != "torque":
            r_ = lambda x: float(np.sqrt((x**2).mean()))
            print("    base torque and policy residual (start frame 0), per joint: rms base [N m] | rms residual [N m] | residual / base | residual limit [N m] | share of steps at the limit")
            for jj, i in enumerate(C):
                lim = float(env.scale[jj]) * args.res_scale
                print(f"      {names[i]:18s} {r_(TB[:L, 0, jj]):8.1f} | {r_(TR[:L, 0, jj]):8.2f} | {r_(TR[:L, 0, jj]) / max(r_(TB[:L, 0, jj]), 1e-9):6.1%} | {lim:7.1f} | {np.mean(np.abs(ACT[:L, 0, jj]) > 0.99):6.1%}")
            print(f"      {'all leg joints':18s} {r_(TB[:L, 0][:, leg]):8.1f} | {r_(TR[:L, 0][:, leg]):8.2f} | {r_(TR[:L, 0][:, leg]) / r_(TB[:L, 0][:, leg]):6.1%}")
            # ---- how far the same starts get when the policy output is scaled down: 1 = as trained, 0 = the base controller alone
            print("    the same starts with the policy output multiplied by a gain (1 = as trained, 0 = base controller alone): time walked [s]")
            for gain in (1.0, 0.5, 0.25, 0.0):
                env.reset_idx(torch.arange(n, device=dev), torch.as_tensor(starts, device=dev))
                act_, sv = torch.ones(n, dtype=torch.bool, device=dev), np.zeros(n, dtype=int)
                with torch.no_grad():
                    for k in range(env.T):
                        a_ = policy(TensorDict({"policy": env.obs()}, batch_size=[n]))
                        _, _, bad_, trunc_, _ = env.step(gain * a_.clamp(-1, 1), auto_reset=False)
                        sv += (act_ & ~bad_).cpu().numpy()
                        act_ &= ~(bad_ | trunc_)
                        if not act_.any():
                            break
                print(f"      gain {gain:4.2f}: " + "  ".join(f"{sv[j] * env.dt:5.2f}" for j in range(n)) + "   (of " + "  ".join(f"{(env.T - 1 - s_) * env.dt:5.2f}" for s_ in starts) + ")")
        np.savez(os.path.join(run, f"eval{sfx}.npz"), q=qs, q_ref=q_ref, tau_policy=TP[:L, 0], tau_paired=TD[:L, 0], dof_names=np.array(names), ctrl_idx=np.array(C), dt=env.dt,
                 tau_base=TB[:L, 0], tau_res=TR[:L, 0], action=ACT[:L, 0], root_force=RX[:L, 0, 0], root_policy=RX[:L, 1, 0], eff=np.asarray(env.cpu.eff), grf_time=GR[:L, 0, 0], grf_solver=GR[:L, 1, 0], grf_meas=GR[:L, 2, 0], mom_time=GR[:L, 3, 0], mom_solver=GR[:L, 4, 0], mom_meas=GR[:L, 5, 0], ankle=GR[:L, 6, 0], grf_weight=GW[:L, 0],
                 cop_ref=np.load(args.clip, allow_pickle=False)["cop_ref"], ankle_ref=np.asarray(env.cpu.PR).transpose(1, 0, 2), bw=bw, res_limit=env.scale.cpu().numpy() * (1.0 if args.action_mode == "torque" else args.res_scale))
        zc = np.load(args.clip, allow_pickle=False)
        q_pol = q_ref.copy(); q_pol[: L + 1] = qs
        np.savez(os.path.join(run, f"render{sfx}.npz"), frame0=zc["frame0"], frame1=zc["frame1"], q_ref=q_ref, cop_ref=zc["cop_ref"], q_wn0=q_pol)
        print(f"  wrote {run}/eval{sfx}.npz and render{sfx}.npz (for plot_policy_torques.py and render_clip.py --wn 0 of the CPU project)")
