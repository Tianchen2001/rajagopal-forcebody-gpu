"""Ground reaction of a policy rollout against the measured one (start frame 0 of `train.py --eval`, which writes eval.npz).

Per foot, the simulated ground reaction is the sum of two parts: the wrench by time (measured minus what the solver contact gives on the
reference, times a weight that fades with the foot height deviation) and the contacts of the MuJoCo solver. On the reference the sum is the
measured force exactly; away from it the weight drops and the solver contacts take over. Figure, one column per foot:
  row 1-3  force up / forward / lateral: measured, simulated (sum), and the solver part alone
  row 4    weight of the wrench by time
  row 5    centre of pressure along the walking direction, relative to the measured one (loaded frames only)
Printed: error per component, per footstep the vertical impulse of the simulation relative to the measured one, and the check that the
centre of pressure recomputed from the measured wrench at the ankle gives back the measured centre of pressure.

  uv run python scripts/plot_grf.py out/<run> --png out/<run>/grf.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--file", default="eval.npz")
ap.add_argument("--png", default=None)
ap.add_argument("--t0", type=float, default=0.0, help="start of the time window [s]")
ap.add_argument("--t1", type=float, default=None, help="end of the time window [s]")
ap.add_argument("--load", type=float, default=0.05, help="a foot counts as loaded above this share of body weight (measured vertical force)")
args = ap.parse_args()

z = np.load(os.path.join(args.run, args.file), allow_pickle=False)
assert "grf_time" in z.files, "eval.npz has no ground reaction: run train.py --eval again with the current train.py"
dt, bw = float(z["dt"]), float(z["bw"])
Ft, Fs, Fm, w = z["grf_time"], z["grf_solver"], z["grf_meas"], z["grf_weight"]          # (L, foot, 3), weight (L, foot)
L = len(Ft)
sim = Ft + Fs
Msim, Mm, ank = z["mom_time"] + z["mom_solver"], z["mom_meas"], z["ankle"]
cop_ref, ank_ref = z["cop_ref"][:L], z["ankle_ref"][:L]
t = np.arange(L) * dt
UP, FOOT, COMP = 1, ("foot 0 (right)", "foot 1 (left)"), (("up", 1), ("forward", 0), ("lateral", 2))
on = Fm[..., UP] > args.load * bw
rms = lambda x: float(np.sqrt((x**2).mean())) if x.size else float("nan")


def cop(F, M, a, ground):
    """centre of pressure on the plane y = ground from a force and its moment about the point a (y up); a free moment about y drops out"""
    ry = ground - a[:, UP]
    fy = np.where(np.abs(F[:, UP]) > 1e-6, F[:, UP], np.nan)
    return a[:, 0] + (M[:, 2] + ry * F[:, 0]) / fy, a[:, 2] + (ry * F[:, 2] - M[:, 0]) / fy


print(f"{args.run}: {L} steps ({L * dt:.2f} s), body weight {bw:.0f} N; a foot is loaded when the measured vertical force is above {args.load:.0%} of body weight")
print("  error of the simulated ground reaction (simulated minus measured), in % of body weight")
print("  foot           | loaded frames: rms up / forward / lateral | largest up | unloaded frames: simulated rms up | weight on loaded frames: mean / min | solver share of simulated up")
for c in range(2):
    e = (sim[:, c] - Fm[:, c]) / bw * 100
    o = on[:, c]
    print(f"  {FOOT[c]:14s} | {rms(e[o, 1]):6.1f} / {rms(e[o, 0]):5.1f} / {rms(e[o, 2]):5.1f} | {np.abs(e[o, 1]).max() if o.any() else np.nan:6.1f} | {rms(sim[~o, c, UP]) / bw * 100:6.1f} | "
          f"{w[o, c].mean() if o.any() else np.nan:5.2f} / {w[o, c].min() if o.any() else np.nan:5.2f} | {Fs[o, c, UP].sum() / max(sim[o, c, UP].sum(), 1e-9):6.1%}")
tot = (sim - Fm).sum(1) / bw * 100
print(f"  both feet together: rms up {rms(tot[:, 1]):.1f}, forward {rms(tot[:, 0]):.1f}, lateral {rms(tot[:, 2]):.1f} % of body weight")
if "root_force" in z.files:
    print(f"  pelvis force in the same rollout: rms {rms(z['root_force'][:L, 3:6]):.1f} N = {rms(z['root_force'][:L, 3:6]) / bw:.1%} of body weight")

print("  per footstep (a stretch of loaded frames in the data): vertical impulse simulated / measured | rms error up [% BW] | mean weight | CoP error along walking, rms [cm]")
CX = []
for c in range(2):
    ground = np.nanmedian(cop_ref[on[:, c], c, UP]) if on[:, c].any() else 0.0
    xs, zs = cop(sim[:, c], Msim[:, c], ank[:, c], ground)
    xm, zm = cop(Fm[:, c], Mm[:, c], ank_ref[:, c], ground)
    CX.append((xs, xm))
    o = on[:, c]
    if o.any():
        print(f"    {FOOT[c]}: centre of pressure from the measured wrench at the ankle minus the measured centre of pressure: rms {rms((xm - cop_ref[:, c, 0])[o]) * 100:.2f} cm (check, should be about 0)")
    edges = np.flatnonzero(np.diff(np.r_[0, o.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 10:
            continue
        s_ = slice(a, b)
        print(f"    {FOOT[c]} {a * dt:5.2f}-{b * dt:5.2f} s: {sim[s_, c, UP].sum() / Fm[s_, c, UP].sum():6.2f} | {rms((sim[s_, c, UP] - Fm[s_, c, UP]) / bw * 100):6.1f} | {w[s_, c].mean():5.2f} | {rms(np.nan_to_num((xs - xm)[s_])) * 100:6.2f}")

if args.png:
    INK, MEAS, SIM, SOL = "#1f2328", "#6e7781", "#2a78d6", "#d9730d"
    k0, k1 = int(args.t0 / dt), L if args.t1 is None else min(L, int(args.t1 / dt))
    s_ = slice(k0, k1)
    fig, ax = plt.subplots(5, 2, figsize=(15, 13), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1, 1, 0.6, 0.9]))
    for c in range(2):
        for r, (lab, i) in enumerate(COMP):
            a = ax[r, c]
            a.plot(t[s_], Fm[s_, c, i] / bw, color=MEAS, lw=2.0, label="measured")
            a.plot(t[s_], sim[s_, c, i] / bw, color=SIM, lw=1.4, label="simulated (by time + solver)")
            a.plot(t[s_], Fs[s_, c, i] / bw, color=SOL, lw=1.0, label="solver contacts alone")
            a.set_ylabel(f"{lab} [body weight]", color=INK)
            if r == 0:
                a.set_title(FOOT[c], color=INK, loc="left")
                a.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
        ax[3, c].plot(t[s_], w[s_, c], color=INK, lw=1.2)
        ax[3, c].set_ylim(-0.05, 1.05); ax[3, c].set_ylabel("weight of the\nwrench by time", color=INK)
        xs, xm = CX[c]
        d = np.where(on[:, c], (xs - xm) * 100, np.nan)
        ax[4, c].plot(t[s_], d[s_], color=SIM, lw=1.2)
        ax[4, c].axhline(0, color=MEAS, lw=0.8)
        ax[4, c].set_ylim(-15, 15); ax[4, c].set_ylabel("CoP along walking,\nsimulated - measured [cm]", color=INK)
        ax[4, c].set_xlabel("time [s]", color=INK)
    for a in ax.ravel():
        a.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle(f"{os.path.basename(os.path.normpath(args.run))}: ground reaction of the rollout against the measured one", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.png, dpi=130)
    print(f"saved {args.png}")
