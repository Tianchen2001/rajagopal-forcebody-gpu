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
ap.add_argument("--ground", default="contact", choices=["contact", "none"])
ap.add_argument("--action_mode", default="torque", choices=["torque", "residual"])
ap.add_argument("--tc", type=float, default=0.02)
ap.add_argument("--rho", type=float, default=0.9)
ap.add_argument("--rate_w", type=float, default=0.0, help="weight of the action-rate penalty (sum over joints of the squared action change)")
ap.add_argument("--no_last_action", action="store_true")
ap.add_argument("--term_rot", type=float, default=1.0)
ap.add_argument("--term_pos", type=float, default=0.5)
ap.add_argument("--horizon", type=int, default=500)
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
args = ap.parse_args()
run = os.path.join(args.out, args.name)
os.makedirs(run, exist_ok=True)
ENV_KEYS = ("ground", "action_mode", "tc", "rho", "rate_w", "no_last_action", "term_rot", "term_pos", "horizon")
if args.eval or args.resume:                        # environment settings come from the run folder
    saved = json.load(open(os.path.join(run, "args.json")))
    for k in ENV_KEYS:
        setattr(args, k, saved[k])
torch.manual_seed(args.seed)


def make_env(n, **over):
    kw = dict(device=args.device, ground=args.ground, action_mode=args.action_mode, tc=args.tc, rho=args.rho, rate_w=args.rate_w, obs_last_action=not args.no_last_action,
              term_rot=args.term_rot, term_pos=args.term_pos, horizon=args.horizon, seed=args.seed)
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
    if args.resume:
        runner.load(latest())
        print(f"resumed from {latest()}")
    print(f"run {run}: {args.num_envs} worlds on {args.device}, {env.num_obs} observations, {env.num_actions} actions, action mode {args.action_mode}, ground {args.ground}; "
          f"{args.num_envs * args.steps_per_env:,} steps per iteration, {args.iters} iterations = {args.num_envs * args.steps_per_env * args.iters:.2e} steps")
    print("  watch 'Mean episode length' (steps of 10 ms survived, at most the horizon) and 'Mean reward'")
    runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=False)
    runner.save(os.path.join(run, f"model_{runner.current_learning_iteration}.pt"))
else:
    starts = [s for s in range(0, 10**6, 100)]
    env = make_env(1, rsi=False, horizon=10**9)
    starts = [s for s in starts if s < env.T - 100]
    env = make_env(len(starts), rsi=False, horizon=10**9)
    runner = OnPolicyRunner(RslVecEnv(env, cfg=vars(args)), train_cfg, log_dir=None, device=args.device)
    runner.load(latest())
    policy = runner.get_inference_policy(device=args.device)
    dev, n = env.device, len(starts)
    env.reset_idx(torch.arange(n, device=dev), torch.as_tensor(starts, device=dev))
    names, C = env.names, env.cpu.ctrl_idx
    leg = [j for j, i in enumerate(C) if names[i].split("_")[0] in ("hip", "knee", "ankle")]
    active = torch.ones(n, dtype=torch.bool, device=dev)       # still running: not terminated and not at the end of the clip
    surv = np.zeros(n, dtype=int)
    Q, TP, TD, ER, ACT = [], [], [], [], []
    obs = RslVecEnv(env).get_observations()
    from tensordict import TensorDict

    with torch.no_grad():
        for k in range(env.T):
            a = policy(TensorDict({"policy": env.obs()}, batch_size=[n]))
            _, _, bad, trunc, info = env.step(a, auto_reset=False)
            Q.append(env.qpos[:, env.adr].cpu().numpy().copy()); TP.append(info["tau_policy"].cpu().numpy().copy()); TD.append(info["tau_data"].cpu().numpy().copy())
            ER.append(info["err_rot_deg"].cpu().numpy().copy()); ACT.append(a.clamp(-1, 1).cpu().numpy().copy())
            surv += (active & ~bad).cpu().numpy()
            active &= ~(bad | trunc)
            if not active.any():
                break
    Q, TP, TD, ER, ACT = (np.array(x) for x in (Q, TP, TD, ER, ACT))
    q_ref = env.cpu.q_ref
    print(f"deterministic policy from {latest()}, started on the reference at several frames (termination: {args.term_rot} rad / {args.term_pos} m)")
    for j, s in enumerate(starts):
        L = surv[j]
        e, d = ER[:L, j], (TP[:L, j] - TD[:L, j])[:, leg]
        print(f"  start frame {s:3d}: survived {L * env.dt:5.2f} s of {(env.T - 1 - s) * env.dt:.2f} s, largest joint error mean {e.mean() if L else np.nan:.2f} deg / max {e.max() if L else np.nan:.2f} deg, "
              f"leg torque minus paired torque rms {np.sqrt((d**2).mean()) if L else np.nan:.1f} N m (paired rms {np.sqrt((TD[:L, j][:, leg]**2).mean()) if L else np.nan:.1f})")
    L = surv[0]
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
        np.savez(os.path.join(run, "eval.npz"), q=qs, q_ref=q_ref, tau_policy=TP[:L, 0], tau_paired=TD[:L, 0], dof_names=np.array(names), ctrl_idx=np.array(C), dt=env.dt)
        zc = np.load(args.clip, allow_pickle=False)
        q_pol = q_ref.copy(); q_pol[: L + 1] = qs
        np.savez(os.path.join(run, "render.npz"), frame0=zc["frame0"], frame1=zc["frame1"], q_ref=q_ref, cop_ref=zc["cop_ref"], q_wn0=q_pol)
        print(f"  wrote {run}/eval.npz and render.npz (for plot_policy_torques.py and render_clip.py --wn 0 of the CPU project)")
