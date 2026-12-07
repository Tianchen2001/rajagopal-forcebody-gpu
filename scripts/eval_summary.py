"""Compact table: does each policy's torque match the paired (ID) torque? Mean +- sd over seeds.

Reads eval*.npz written by `train.py --eval` (deterministic rollout from frame 0). Each group is LABEL=RUN_DIR,RUN_DIR,...
  uv run python eval_summary.py torque=out/flat_torque_s0,out/flat_torque_s1,out/flat_torque_s2 [wrench=...] [id=...] [residual=...]
  --file eval_1000.npz   evaluate another checkpoint's file (written by train.py --eval --ckpt 1000)
Columns (leg joints = hip, knee, ankle, subtalar, mtp; both sides):
  surv      seconds survived of the clip
  track     joint angle rms error [deg]
  dtau      rms(policy - paired) [N m], raw and after a 6 Hz zero-phase low-pass
  rel       low-pass rms error / paired rms [%]
  corr      low-pass correlation with the paired torque, mean over leg joints
  base/res  rms of base torque and of the policy part (residual / id modes) [N m]
  dGRF      rms(simulated - measured) vertical ground force, both feet [% BW]
  w         mean weight of the data wrench on loaded frames (1 = foot on its reference height)
"""
import argparse
import os

import numpy as np
from scipy.signal import butter, filtfilt

ap = argparse.ArgumentParser()
ap.add_argument("groups", nargs="+")
ap.add_argument("--file", default="eval.npz")
ap.add_argument("--cut", type=float, default=6.0)
args = ap.parse_args()
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))


def one(path):
    z = np.load(os.path.join(path, args.file), allow_pickle=False)
    names = [str(z["dof_names"][i]) for i in z["ctrl_idx"]]
    leg = [k for k, n in enumerate(names) if n.split("_")[0] in ("hip", "knee", "ankle", "subtalar", "mtp")]
    dt = float(z["dt"])
    tp, td = z["tau_policy"][:, leg], z["tau_paired"][:, leg]
    L = len(tp)
    b, a = butter(2, args.cut * 2 * dt)
    lp = (lambda x: filtfilt(b, a, x, axis=0)) if L > 12 else (lambda x: x)
    tpl, tdl = lp(tp), lp(td)
    q, qr = z["q"], z["q_ref"]
    n = min(L, len(q) - 1, len(qr) - 1)
    rot = [i for i in range(qr.shape[1]) if i < 3 or i >= 6]
    r = dict(surv=L * dt, track=np.degrees(rms(q[1:n + 1, rot] - qr[1:n + 1, rot])),
             dtau=rms(tp - td), dtau_lp=rms(tpl - tdl), rel=100 * rms(tpl - tdl) / rms(tdl),
             corr=float(np.nanmean([np.corrcoef(tpl[:, k], tdl[:, k])[0, 1] for k in range(len(leg))])))
    if "tau_res" in z.files:
        r["base"], r["res"] = rms(z["tau_base"][:, leg]), rms(z["tau_res"][:, leg])
    if "grf_meas" in z.files:
        gs, gm, bw = z["grf_time"] + z["grf_solver"], z["grf_meas"], float(z["bw"])
        r["dGRF"] = 100 * rms(gs[..., 1] - gm[..., 1]) / bw
        loaded = gm[..., 1] > 0.05 * bw
        r["w"] = float(z["grf_weight"][loaded].mean()) if loaded.any() else np.nan
    return r


cols = ["surv", "track", "dtau", "dtau_lp", "rel", "corr", "base", "res", "dGRF", "w"]
fmt = dict(surv="{:.2f}", track="{:.2f}", dtau="{:.1f}", dtau_lp="{:.1f}", rel="{:.0f}", corr="{:.3f}", base="{:.1f}", res="{:.1f}", dGRF="{:.1f}", w="{:.2f}")
print(f"file {args.file}, leg joints, low-pass {args.cut} Hz")
print(f"{'run':28s} " + " ".join(f"{c:>13}" for c in cols))
for g in args.groups:
    label, dirs = g.split("=", 1) if "=" in g else (g, g)
    R = []
    for d in dirs.split(","):
        try:
            r = one(d)
        except FileNotFoundError:
            print(f"  {d}: no {args.file}"); continue
        R.append(r)
        print(f"  {os.path.basename(d.rstrip('/')):26s} " + " ".join(f"{fmt[c].format(r[c]):>13}" if c in r else f"{'-':>13}" for c in cols))
    if len(R) > 1:
        cell = lambda c: (fmt[c].format(np.mean([r[c] for r in R])) + "±" + fmt[c].format(np.std([r[c] for r in R]))) if all(c in r for r in R) else "-"
        print(f"{label + ' (mean±sd)':28s} " + " ".join(f"{cell(c):>13}" for c in cols))
