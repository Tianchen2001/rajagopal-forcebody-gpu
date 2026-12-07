"""Training progress at a glance: N rollouts of one run at several checkpoints, saved for render_grid.py.

For every checkpoint, N worlds start on the reference at --t0 and run to the end of the clip with the termination of training
(term_rot / term_pos from args.json). By default the actions are SAMPLED from the policy distribution (as during training), so the N
worlds differ and show the spread of outcomes at that stage; --deterministic uses the mean action, then pass --spread to start the
worlds at frames spread over the clip instead (otherwise they would all be identical).

  uv run python scripts/rollout_grid.py <model.xml> <clip.npz> --name RUN --ckpts 0 200 500 1000 2000 4999 [--n 16] [--t0 0]
writes out/RUN/grid_<ckpt>.npz: q (steps+1, N, ndof) generalized coordinates, death (N,) step at which the world terminated
(-1 = reached the end), t0 (N,), q_ref, dt, ckpt, name
"""
import argparse
import json
import os

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from rajagopal_forcebody_gpu.env import FBWarpEnv
from rajagopal_forcebody_gpu.rsl import RslVecEnv

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("clip")
ap.add_argument("--name", required=True)
ap.add_argument("--out", default="out")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--ckpts", type=int, nargs="+", required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--t0", type=int, default=0)
ap.add_argument("--deterministic", action="store_true")
ap.add_argument("--spread", action="store_true", help="start frames spread evenly over the clip (from --t0 to 1 s before the end)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
run = os.path.join(args.out, args.name)
a = json.load(open(os.path.join(run, "args.json")))
torch.manual_seed(args.seed)

kw = dict(device=args.device, ground=a["ground"], action_mode=a["action_mode"], tc=a.get("tc", 0.02), rho=a.get("rho", 0.9), rate_w=a.get("rate_w", 0.0),
          obs_last_action=not a.get("no_last_action", False), term_rot=a.get("term_rot", 1.0), term_pos=a.get("term_pos", 0.5), horizon=10**9, rsi=False,
          future=tuple(a.get("future", [1, 5, 10])), seed=args.seed, res_scale=a.get("res_scale", 1.0), id_wn=a.get("id_wn", 0.0), id_root=a.get("id_root", 0.0),
          id_root_up=not a.get("id_root_no_up", False), root_action=a.get("root_action", False), root_scale=a.get("root_scale", 1.0), root_w=a.get("root_w", 0.0), obs_grf=a.get("obs_grf", False))
env = FBWarpEnv(args.xml, args.clip, args.n, **kw)
model_cfg = dict(class_name="MLPModel", hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
train_cfg = dict(num_steps_per_env=a.get("steps_per_env", 24), save_interval=100, run_name=args.name, logger="tensorboard", obs_groups=dict(actor=["policy"], critic=["policy"]),
                 algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=4, clip_param=0.2, gamma=0.99, lam=0.95, value_loss_coef=1.0, entropy_coef=0.0,
                                learning_rate=1e-3, max_grad_norm=1.0, use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.01),
                 actor=dict(model_cfg, distribution_cfg=dict(class_name="GaussianDistribution", init_std=a.get("init_std", 0.135), std_type="log")), critic=dict(model_cfg))
runner = OnPolicyRunner(RslVecEnv(env, cfg=a), train_cfg, log_dir=None, device=args.device)
dev, n = env.device, args.n
if args.spread:
    t0 = np.linspace(args.t0, env.T - 1 - int(round(1.0 / env.dt)), n).astype(int)
else:
    t0 = np.full(n, args.t0)
steps = env.T - 1 - int(t0.min())

for ck in args.ckpts:
    f = os.path.join(run, f"model_{ck}.pt")
    if not os.path.isfile(f):
        print(f"{f}: missing, skipped"); continue
    runner.load(f)
    policy = runner.get_inference_policy(device=args.device)
    env.reset_idx(torch.arange(n, device=dev), torch.as_tensor(t0, device=dev))
    active = torch.ones(n, dtype=torch.bool, device=dev)
    death = np.full(n, -1)
    Q = [env.qpos[:, env.adr].cpu().numpy().copy()]
    with torch.no_grad():
        for k in range(steps):
            act = policy(TensorDict({"policy": env.obs()}, batch_size=[n]), stochastic_output=not args.deterministic).clamp(-1, 1)
            _, _, bad, trunc, _ = env.step(act, auto_reset=False)
            q = env.qpos[:, env.adr].cpu().numpy().copy()
            q[~active.cpu().numpy()] = Q[-1][~active.cpu().numpy()]          # finished worlds keep their last pose
            Q.append(q)
            newly = (active & bad).cpu().numpy()
            death[newly] = k + 1
            active &= ~(bad | trunc)
            if not active.any():
                break
    Q = np.array(Q)
    out = os.path.join(run, f"grid_{ck}.npz")
    np.savez(out, q=Q, death=death, t0=t0, q_ref=env.cpu.q_ref, dt=env.dt, ckpt=ck, name=args.name, dof_names=np.array(env.names))
    ok = (death < 0).sum()
    print(f"{args.name} ckpt {ck:5d}: {ok}/{n} reach the end; survived [s] " + " ".join(f"{((d if d >= 0 else len(Q) - 1) * env.dt):.1f}" for d in death) + f"  -> {out}")
