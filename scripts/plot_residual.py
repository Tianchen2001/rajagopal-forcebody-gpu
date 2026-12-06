"""What the residual policy does on top of the base torque (residual and id action modes).

Reads out/<name>/eval.npz written by `train.py --eval` (deterministic policy from frame 0). One column per joint, three rows:
  1  torques: paired (grey), base (blue) and base + residual (orange)
  2  the residual alone, with its limit (res_scale x joint scale) as dotted lines
  3  tracking error of the joint [deg]
Printed per joint: rms of base and residual, and a least-squares fit of the residual as a feedback on the joint's own error,
    residual ~ -kp * e - kd * de/dt + c        (e = joint angle minus reference, at the state the action was computed from)
with R^2 (how much of the residual is such a feedback) and, from kp, kd and the inertia the joint sees, the frequency and damping
ratio this feedback corresponds to.

usage: python scripts/plot_residual.py out/RUN --png out/RUN/residual_leg_r.png [--coords leg_r] [--t0 0 --t1 8]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--png", required=True)
ap.add_argument("--coords", nargs="*", default=["leg_r"])
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=1e9)
ap.add_argument("--skip", type=float, default=0.3, help="seconds at the start left out of the statistics")
args = ap.parse_args()

z = np.load(os.path.join(args.run, "eval.npz"), allow_pickle=False)
assert "tau_base" in z.files, "this eval.npz was written before base and residual were recorded: run train.py --eval again"
names = [str(x) for x in z["dof_names"]]
C = [int(i) for i in z["ctrl_idx"]]
cn = [names[i] for i in C]
dt = float(z["dt"])
base, res, paired, lim, eff = z["tau_base"], z["tau_res"], z["tau_paired"], z["res_limit"], z["eff"]
T = len(base)
t = np.arange(T) * dt
e = z["q"][:T][:, C] - z["q_ref"][:T][:, C]                    # error of the state the action of step k was computed from [rad]
de = np.vstack([np.zeros((1, e.shape[1])), np.diff(e, axis=0)]) / dt
e_next = np.degrees(z["q"][1:T + 1][:, C] - z["q_ref"][1:T + 1][:, C])

grp = lambda side, keys: [nm for nm in cn if nm.endswith("_" + side) and nm.split("_")[0] in keys]
SETS = {"leg_r": grp("r", ("hip", "knee", "ankle")), "leg_l": grp("l", ("hip", "knee", "ankle")), "lumbar": [nm for nm in cn if nm.startswith("lumbar")],
        "arm_r": grp("r", ("arm", "elbow", "pro")), "arm_l": grp("l", ("arm", "elbow", "pro"))}
SETS["lower"], SETS["upper"], SETS["all"] = SETS["leg_r"] + SETS["leg_l"], SETS["lumbar"] + SETS["arm_r"] + SETS["arm_l"], cn
coords = []
for c in args.coords:
    coords += SETS[c] if c in SETS else [c]
idx = [cn.index(c) for c in coords]
K0 = min(int(round(args.skip / dt)), max(T // 4, 0))
rms = lambda x: float(np.sqrt((x[K0:]**2).mean()))

print(f"{args.run}: {T} steps ({T * dt:.2f} s); statistics without the first {args.skip:g} s")
print("  residual as feedback on the joint's own error: residual ~ -kp e - kd de/dt + c")
print(f"  {'joint':18s} | rms paired  base  residual [N m] | residual / base | at limit | R2 of the fit |   kp [N m/rad]   kd [N m s/rad] | as a PD: frequency [Hz], damping ratio")
FIT = {}
for j, nm in enumerate(cn):
    A = np.stack([-e[K0:, j], -de[K0:, j], np.ones(T - K0)], axis=1)
    w, *_ = np.linalg.lstsq(A, res[K0:, j], rcond=None)
    r = res[K0:, j] - A @ w
    r2 = 1.0 - r.var() / max(res[K0:, j].var(), 1e-12)
    kp, kd = w[0], w[1]
    f = np.sqrt(kp / eff[j]) / (2 * np.pi) if kp > 0 else np.nan
    zeta = kd / (2 * np.sqrt(kp * eff[j])) if kp > 0 else np.nan
    FIT[nm] = (kp, kd, w[2], r2)
    print(f"  {nm:18s} | {rms(paired[:, j]):9.1f} {rms(base[:, j]):6.1f} {rms(res[:, j]):8.2f}       | {rms(res[:, j]) / max(rms(base[:, j]), 1e-9):14.1%} | {np.mean(np.abs(z['action'][K0:, j]) > 0.99):7.1%} | {r2:12.2f} | {kp:14.1f} {kd:15.2f} | {f:10.1f} {zeta:12.2f}")
leg = [j for j, nm in enumerate(cn) if nm.split("_")[0] in ("hip", "knee", "ankle")]
print(f"  all leg joints: rms paired {rms(paired[:, leg]):.1f}, base {rms(base[:, leg]):.1f}, residual {rms(res[:, leg]):.2f} N m; base - paired {rms((base - paired)[:, leg]):.1f}, total - paired {rms((base + res - paired)[:, leg]):.1f}")
if "root_force" in z.files and np.abs(z["root_force"]).max() > 0:
    rf, rp = z["root_force"], z["root_policy"]
    print(f"  pelvis: total force rms {rms(rf[:, 3:]):.1f} N, moment {rms(rf[:, :3]):.1f} N m; asked by the policy: {rms(rp[:, 3:]):.1f} N, {rms(rp[:, :3]):.1f} N m")

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C_PAIR, C_BASE, C_TOT, C_RES = "#9a9a9a", "#257de0", "#f47230", "#00a37a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
sel = (t >= args.t0) & (t <= args.t1)
fig, axes = plt.subplots(3, len(coords), figsize=(max(5.0 * len(coords), 9.0), 8.0), sharex=True, squeeze=False)
for col, (j, nm) in enumerate(zip(idx, coords)):
    ax = axes[0, col]
    ax.plot(t[sel], paired[sel, j], color=C_PAIR, lw=2.6, label="paired")
    ax.plot(t[sel], base[sel, j], color=C_BASE, lw=1.2, label="base")
    ax.plot(t[sel], (base + res)[sel, j], color=C_TOT, lw=1.0, label="base + residual")
    ax.set_title(nm, loc="left", color=INK, fontsize=11)
    ax = axes[1, col]
    ax.axhline(0.0, color=MUTED, lw=0.8)
    for sgn in (-1, 1):
        ax.axhline(sgn * lim[j], color=MUTED, lw=0.8, ls=":")
    ax.plot(t[sel], res[sel, j], color=C_RES, lw=1.0, label="residual")
    kp, kd, c0, r2 = FIT[nm]
    ax.plot(t[sel], (-kp * e[:, j] - kd * de[:, j] + c0)[sel], color=INK, lw=0.8, label="fit: feedback on own error")
    ax.text(1.0, 1.01, f"rms {rms(res[:, j]):.2f} N m, R2 of the fit {r2:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
    ax = axes[2, col]
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.plot(t[sel], e_next[sel, j], color=C_TOT, lw=1.0)
    ax.set_xlabel("time [s]")
    for r_ in range(3):
        axes[r_, col].grid(color=GRID, lw=0.8)
axes[0, 0].set_ylabel("torque [N m]"); axes[1, 0].set_ylabel("residual [N m]"); axes[2, 0].set_ylabel("tracking error [deg]")
h0, l0 = axes[0, 0].get_legend_handles_labels(); h1, l1 = axes[1, 0].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96))
os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
fig.savefig(args.png, dpi=150)
print(f"saved {args.png}")
