"""Tracking error and joint torque error of one or several trained policies over time.

Reads out/<name>/eval.npz written by `train.py --eval` (deterministic policy from frame 0). One column per joint, three rows:
  1  tracking error: joint angle of the policy minus the reference [deg]
  2  torque error: policy torque minus paired torque at every 10 ms step [N m]
  3  the same after a low-pass filter (default 6 Hz, zero phase): the slow part of the torque error without the jitter
The printed table gives the rms of each per joint and run; with --bars a second figure shows these rms values as bars.

usage: python scripts/plot_errors.py out/RUN_A [out/RUN_B ...] --png out/errors_leg_r.png [--coords leg_r] [--t0 0 --t1 8] [--cut 6] [--labels a b ...] [--bars out/errors_bars.png]
       coords: joint names or groups leg_r leg_l lumbar arm_r arm_l lower upper all
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--png", required=True)
ap.add_argument("--coords", nargs="*", default=["leg_r"])
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=1e9)
ap.add_argument("--skip", type=float, default=0.3, help="seconds at the start left out of the statistics (start-up, filter edge)")
ap.add_argument("--skip_end", type=float, default=0.1, help="seconds at the end left out of the statistics")
ap.add_argument("--cut", type=float, default=6.0, help="low-pass cut-off [Hz] of the third row")
ap.add_argument("--labels", nargs="*", default=None, help="short run names for the legend, in the order of the runs")
ap.add_argument("--bars", default=None, help="also write a bar chart of the rms values per joint to this file")
args = ap.parse_args()

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894", "#9b59b6"]
assert len(args.runs) <= len(COLORS), f"at most {len(COLORS)} runs in one figure"
Z = [np.load(os.path.join(r, "eval.npz"), allow_pickle=False) for r in args.runs]
labels = [os.path.basename(os.path.normpath(r)) for r in args.runs]
if args.labels:
    labels = list(args.labels) + labels[len(args.labels):]
z0 = Z[0]
names = [str(x) for x in z0["dof_names"]]
C = [int(i) for i in z0["ctrl_idx"]]
cn = [names[i] for i in C]
dt = float(z0["dt"])
T = min(len(z["tau_policy"]) for z in Z)
if any(len(z["tau_policy"]) != T for z in Z):
    print(f"the runs survived different times; comparing the first {T * dt:.2f} s")
t = np.arange(T) * dt
# state after step k is compared with reference frame k + 1; the torque of step k with the paired torque of frame k
E_Q = [np.degrees(z["q"][1:T + 1][:, C] - z["q_ref"][1:T + 1][:, C]) for z in Z]
E_T = [z["tau_policy"][:T] - z["tau_paired"][:T] for z in Z]
b, a = butter(2, args.cut / (0.5 / dt))
E_TL = [filtfilt(b, a, e, axis=0) for e in E_T]
ref = z0["tau_paired"][:T]

grp = lambda side, keys: [nm for nm in cn if nm.endswith("_" + side) and nm.split("_")[0] in keys]
SETS = {"leg_r": grp("r", ("hip", "knee", "ankle")), "leg_l": grp("l", ("hip", "knee", "ankle")), "lumbar": [nm for nm in cn if nm.startswith("lumbar")],
        "arm_r": grp("r", ("arm", "elbow", "pro")), "arm_l": grp("l", ("arm", "elbow", "pro"))}
SETS["lower"], SETS["upper"], SETS["all"] = SETS["leg_r"] + SETS["leg_l"], SETS["lumbar"] + SETS["arm_r"] + SETS["arm_l"], cn
coords = []
for c in args.coords:
    coords += SETS[c] if c in SETS else [c]
idx = [cn.index(c) for c in coords]

K0, K1 = int(round(args.skip / dt)), T - int(round(args.skip_end / dt))
rms = lambda x: float(np.sqrt((x[K0:K1]**2).mean()))
leg = [j for j, nm in enumerate(cn) if nm.split("_")[0] in ("hip", "knee", "ankle")]
print(f"{T} steps ({T * dt:.2f} s); statistics without the first {args.skip:g} s and the last {args.skip_end:g} s; low-pass {args.cut:g} Hz")
print(f"  {'joint':18s} {'paired rms':>10} | per run: tracking error rms [deg], largest [deg], torque error rms [N m], low-pass torque error rms [N m]")
print(f"  {'':18s} {'':>10} | " + " | ".join(f"{lb[:34]:>34}" for lb in labels))
for j, nm in enumerate(cn):
    print(f"  {nm:18s} {rms(ref[:, j]):10.1f} | " + " | ".join(f"{rms(eq[:, j]):7.2f} {np.abs(eq[K0:K1, j]).max():8.2f} {rms(et[:, j]):8.1f} {rms(el[:, j]):8.1f}" for eq, et, el in zip(E_Q, E_T, E_TL)))
print(f"  {'all leg joints':18s} {rms(ref[:, leg]):10.1f} | " + " | ".join(f"{rms(eq[:, leg]):7.2f} {np.abs(eq[K0:K1][:, leg]).max():8.2f} {rms(et[:, leg]):8.1f} {rms(el[:, leg]):8.1f}" for eq, et, el in zip(E_Q, E_T, E_TL)))
print(f"  {'all joints':18s} {rms(ref):10.1f} | " + " | ".join(f"{rms(eq):7.2f} {np.abs(eq[K0:K1]).max():8.2f} {rms(et):8.1f} {rms(el):8.1f}" for eq, et, el in zip(E_Q, E_T, E_TL)))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
sel = (t >= args.t0) & (t <= args.t1)
ROWS = (("tracking error [deg]", E_Q), ("torque error [N m]", E_T), (f"torque error, {args.cut:g} Hz low-pass [N m]", E_TL))
fig, axes = plt.subplots(3, len(coords), figsize=(max(5.0 * len(coords), 9.0), 8.0), sharex=True, squeeze=False)
for col, (j, nm) in enumerate(zip(idx, coords)):
    for row, (ylabel, data) in enumerate(ROWS):
        ax = axes[row, col]
        ax.axhline(0.0, color=MUTED, lw=0.8, zorder=1)
        for e, lb, colr in zip(data, labels, COLORS):
            ax.plot(t[sel], e[sel, j], color=colr, lw=1.2 if row != 1 else 0.9, label=lb, zorder=2)
        ax.grid(color=GRID, lw=0.8)
        if col == 0:
            ax.set_ylabel(ylabel)
        if row == 0:
            ax.set_title(nm, loc="left", color=INK, fontsize=11)
        ax.text(1.0, 1.01, "rms  " + "  ".join(f"{rms(e[:, j]):.2f}" if row == 0 else f"{rms(e[:, j]):.1f}" for e in data), transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[2, col].set_xlabel("time [s]")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(labels), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96))
os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
fig.savefig(args.png, dpi=150)
print(f"saved {args.png}")

if args.bars:
    fig, axes = plt.subplots(2, 1, figsize=(max(1.1 * len(coords) * max(len(labels), 2) * 0.55 + 2.0, 8.0), 6.0), sharex=True)
    w = 0.8 / len(labels)
    x = np.arange(len(coords))
    for k, (lb, colr) in enumerate(zip(labels, COLORS)):
        off = (k - (len(labels) - 1) / 2) * w
        axes[0].bar(x + off, [rms(E_Q[k][:, j]) for j in idx], width=w * 0.9, color=colr, label=lb)
        axes[1].bar(x + off, [rms(E_T[k][:, j]) for j in idx], width=w * 0.9, color=colr)
    axes[1].plot(x, [rms(ref[:, j]) for j in idx], ls="none", marker="_", ms=26, mew=1.6, color=INK, label="paired torque rms")
    axes[0].set_ylabel("tracking error rms [deg]")
    axes[1].set_ylabel("torque error rms [N m]")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(coords, rotation=30, ha="right")
    axes[0].legend(frameon=False, ncol=len(labels), loc="upper left", bbox_to_anchor=(0.0, 1.18))
    axes[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.bars)), exist_ok=True)
    fig.savefig(args.bars, dpi=150)
    print(f"saved {args.bars}")
