"""Joint torques of one or several trained policies against the paired (ForceBody-consistent) torques.

Reads out/<name>/eval.npz written by `train.py --eval` (deterministic policy from frame 0). One row per joint:
  left   torque at every 10 ms step: paired, and each policy
  right  the same after a low-pass filter (default 6 Hz, zero phase): the slow part of the torque without the jitter
Titles and the printed table: rms of (policy - paired) and the correlation with the paired torque, per run.

usage: python scripts/plot_torques.py out/RUN_A [out/RUN_B ...] --png out/torques_leg_r.png [--coords leg_r] [--t0 0 --t1 3] [--cut 6]
       coords: joint names or groups leg_r leg_l lumbar arm_r arm_l lower upper all
       --trial <ForceBody trial npz>  adds the ForceBody torque uncertainty as a grey band of +-1 sigma around the paired torque
                                      (frames are matched through frame0 in out/RUN_A/render.npz; --sigma_key picks the field)
       --wide                         slide layout: joints as columns, raw torque on top, low-pass below; --labels gives short run names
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
ap.add_argument("--t1", type=float, default=3.0)
ap.add_argument("--skip", type=float, default=0.3, help="seconds at the start left out of the statistics (start-up, filter edge)")
ap.add_argument("--skip_end", type=float, default=0.1, help="seconds at the end left out of the statistics (the policies let go in the last frames of the clip)")
ap.add_argument("--cut", type=float, default=6.0, help="low-pass cut-off [Hz] of the right column")
ap.add_argument("--trial", default=None, help="ForceBody trial npz: draw +-1 sigma of the ForceBody torque around the paired torque")
ap.add_argument("--sigma_key", default=None, help="name of the per-frame torque standard deviation in the trial npz (default: found by name)")
ap.add_argument("--wide", action="store_true", help="slide layout: joints as columns, raw on top, low-pass below")
ap.add_argument("--labels", nargs="*", default=None, help="short run names for the legend, in the order of the runs")
args = ap.parse_args()

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894", "#9b59b6"]
Z = [np.load(os.path.join(r, "eval.npz"), allow_pickle=False) for r in args.runs]
labels = [os.path.basename(os.path.normpath(r)) for r in args.runs]
if args.labels:
    labels = list(args.labels) + labels[len(args.labels):]
z0 = Z[0]
names = [str(x) for x in z0["dof_names"]]
cn = [names[int(i)] for i in z0["ctrl_idx"]]
dt = float(z0["dt"])
T = min(len(z["tau_policy"]) for z in Z)
if any(len(z["tau_policy"]) != T for z in Z):
    print(f"the runs survived different times; comparing the first {T * dt:.2f} s")
ref = z0["tau_paired"][:T]
pols = [z["tau_policy"][:T] for z in Z]
t = np.arange(T) * dt
b, a = butter(2, args.cut / (0.5 / dt))
ref_lp, pols_lp = filtfilt(b, a, ref, axis=0), [filtfilt(b, a, p, axis=0) for p in pols]

sig = sig_lp = None
if args.trial:   # ForceBody standard deviation of its inverse-dynamics torque, per frame and coordinate
    zt = np.load(args.trial, allow_pickle=True)
    f0 = int(np.load(os.path.join(args.runs[0], "render.npz"))["frame0"])
    cand = [k for k in zt.files if "tau" in k.lower() and ("sigma" in k.lower() or "std" in k.lower()) and zt[k].ndim == 2 and zt[k].shape[1] == len(names)]
    key = args.sigma_key or (cand[0] if cand else None)
    if key is None:
        raise SystemExit(f"no torque sigma field found in {args.trial}; fields with 'sigma' or 'std': {[k for k in zt.files if 'sigma' in k.lower() or 'std' in k.lower()]} (pass --sigma_key)")
    sig = np.asarray(zt[key], dtype=float)[f0:f0 + T][:, [int(i) for i in z0["ctrl_idx"]]]
    assert len(sig) == T, f"trial has too few frames after frame0 = {f0}"
    sig_lp = filtfilt(b, a, sig, axis=0)
    print(f"ForceBody sigma: field '{key}' of {args.trial}, frames {f0}..{f0 + T - 1}" + (f" (other candidates: {cand[1:]})" if len(cand) > 1 else ""))

grp = lambda side, keys: [nm for nm in cn if nm.endswith("_" + side) and nm.split("_")[0] in keys]
SETS = {"leg_r": grp("r", ("hip", "knee", "ankle")), "leg_l": grp("l", ("hip", "knee", "ankle")), "lumbar": [nm for nm in cn if nm.startswith("lumbar")],
        "arm_r": grp("r", ("arm", "elbow", "pro")), "arm_l": grp("l", ("arm", "elbow", "pro"))}
SETS["lower"], SETS["upper"], SETS["all"] = SETS["leg_r"] + SETS["leg_l"], SETS["lumbar"] + SETS["arm_r"] + SETS["arm_l"], cn
coords = [c for x in args.coords for c in SETS.get(x, [x]) if c in cn]

K0, K1 = int(round(args.skip / dt)), T - int(round(args.skip_end / dt))
rms = lambda x: np.sqrt((x[K0:K1]**2).mean())
corr = lambda x, y: np.corrcoef(x[K0:K1], y[K0:K1])[0, 1]
print(f"{T} steps ({T * dt:.2f} s); statistics without the first {args.skip:g} s and the last {args.skip_end:g} s; low-pass {args.cut:g} Hz")
print(f"  {'joint':18s} {'paired rms':>10} | per run: raw difference rms, low-pass difference rms, low-pass correlation")
print(f"  {'':18s} {'':>10} | " + " | ".join(f"{lb[:26]:>26}" for lb in labels))
leg = [j for j, nm in enumerate(cn) if nm.split("_")[0] in ("hip", "knee", "ankle")]
for j, nm in enumerate(cn):
    print(f"  {nm:18s} {rms(ref[:, j]):10.1f} | " + " | ".join(f"{rms(p[:, j] - ref[:, j]):8.1f} {rms(pl[:, j] - ref_lp[:, j]):8.1f} {corr(pl[:, j], ref_lp[:, j]):+8.2f}" for p, pl in zip(pols, pols_lp)))
print(f"  {'all leg joints':18s} {rms(ref[:, leg]):10.1f} | " + " | ".join(f"{rms((p - ref)[:, leg]):8.1f} {rms((pl - ref_lp)[:, leg]):8.1f} {'':>8}" for p, pl in zip(pols, pols_lp)))

if sig is not None:
    print(f"  {'joint':18s} {'median sigma':>12} | per run: share of steps with |policy - paired| < sigma, raw and low-pass")
    for j, nm in enumerate(cn):
        print(f"  {nm:18s} {np.median(sig[K0:K1, j]):12.1f} | " + " | ".join(f"{(np.abs(p[K0:K1, j] - ref[K0:K1, j]) < sig[K0:K1, j]).mean():8.2f} {(np.abs(pl[K0:K1, j] - ref_lp[K0:K1, j]) < sig_lp[K0:K1, j]).mean():8.2f} {'':>8}" for p, pl in zip(pols, pols_lp)))

sel = (t >= args.t0) & (t <= args.t1)
BAND = "#c9ccd3"
if args.wide:
    fig, axes = plt.subplots(2, len(coords), figsize=(5.2 * len(coords), 5.6), sharex=True, squeeze=False)
    for c, nm in enumerate(coords):
        j = cn.index(nm)
        a0, a1 = axes[0, c], axes[1, c]
        if sig is not None:
            a0.fill_between(t[sel], (ref - sig)[sel, j], (ref + sig)[sel, j], color=BAND, alpha=0.55, lw=0, label="ForceBody ±1σ")
            a1.fill_between(t[sel], (ref_lp - sig_lp)[sel, j], (ref_lp + sig_lp)[sel, j], color=BAND, alpha=0.55, lw=0)
        for k, (p, pl) in enumerate(zip(pols, pols_lp)):
            a0.plot(t[sel], p[sel, j], color=COLORS[k % 4], lw=0.9, alpha=0.9, label=labels[k])
            a1.plot(t[sel], pl[sel, j], color=COLORS[k % 4], lw=1.5)
        a0.plot(t[sel], ref[sel, j], color=INK, lw=1.7, label="paired")
        a1.plot(t[sel], ref_lp[sel, j], color=INK, lw=1.9)
        lim0 = 1.15 * max(np.abs(ref[sel, j]).max(), max(np.percentile(np.abs(p[sel, j]), 99.5) for p in pols))
        a0.set_ylim(-lim0, lim0); a1.set_ylim(-lim0, lim0)
        a0.set_title(nm, fontsize=14, color=INK, weight="bold", pad=8, loc="left")
        a0.text(1.0, 1.02, "diff rms " + " / ".join(f"{rms(p[:, j] - ref[:, j]):.0f}" for p in pols) + " N·m", transform=a0.transAxes, ha="right", va="bottom", fontsize=10.5, color=MUTED)
        a1.text(1.0, 1.02, "diff rms " + " / ".join(f"{rms(pl[:, j] - ref_lp[:, j]):.1f}" for pl in pols_lp) + " N·m", transform=a1.transAxes, ha="right", va="bottom", fontsize=10.5, color=MUTED)
        a1.set_xlabel("time [s]", color=MUTED, fontsize=11); a1.set_xlim(args.t0, min(args.t1, t[-1]))
        for a_ in (a0, a1):
            a_.grid(color=GRID, lw=0.6); a_.set_axisbelow(True); a_.tick_params(colors=MUTED, labelsize=10)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                a_.spines[sp].set_color(GRID)
    axes[0, 0].set_ylabel("every 10 ms step [N·m]", color=INK, fontsize=11.5)
    axes[1, 0].set_ylabel(f"{args.cut:g} Hz low-pass [N·m]", color=INK, fontsize=11.5)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", fontsize=12, frameon=False, ncol=len(l_))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    fig.savefig(args.png, dpi=220, facecolor="white")
    print(f"saved {args.png}")
    raise SystemExit
fig, axes = plt.subplots(len(coords), 2, figsize=(16, 2.5 * len(coords) + 1.2), sharex=True, squeeze=False)
for r, nm in enumerate(coords):
    j = cn.index(nm)
    a0, a1 = axes[r]
    if sig is not None:
        a0.fill_between(t[sel], (ref - sig)[sel, j], (ref + sig)[sel, j], color=BAND, alpha=0.55, lw=0, label="ForceBody ±1σ")
        a1.fill_between(t[sel], (ref_lp - sig_lp)[sel, j], (ref_lp + sig_lp)[sel, j], color=BAND, alpha=0.55, lw=0)
    for k, (p, pl) in enumerate(zip(pols, pols_lp)):
        a0.plot(t[sel], p[sel, j], color=COLORS[k % 4], lw=0.8, alpha=0.85, label=labels[k])
        a1.plot(t[sel], pl[sel, j], color=COLORS[k % 4], lw=1.3, label=labels[k])
    a0.plot(t[sel], ref[sel, j], color=INK, lw=1.6, label="paired")
    a1.plot(t[sel], ref_lp[sel, j], color=INK, lw=1.7, label="paired")
    lim = 1.3 * max(np.abs(ref_lp[sel, j]).max(), max(np.abs(pl[sel, j]).max() for pl in pols_lp))
    a1.set_ylim(-lim, lim)
    lim0 = 1.15 * max(np.abs(ref[sel, j]).max(), max(np.percentile(np.abs(p[sel, j]), 99.5) for p in pols))
    a0.set_ylim(-lim0, lim0)
    a0.set_ylabel(f"{nm}\n[N m]", color=INK)
    a0.set_title("difference rms: " + ", ".join(f"{rms(p[:, j] - ref[:, j]):.0f}" for p in pols) + f"   (paired rms {rms(ref[:, j]):.0f})", loc="right", fontsize=8, color=MUTED, pad=3)
    a1.set_title("difference rms / correlation: " + ", ".join(f"{rms(pl[:, j] - ref_lp[:, j]):.1f} / {corr(pl[:, j], ref_lp[:, j]):+.2f}" for pl in pols_lp), loc="right", fontsize=8, color=MUTED, pad=3)
    for a_ in (a0, a1):
        a_.grid(color=GRID, lw=0.6); a_.set_axisbelow(True); a_.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a_.spines[sp].set_color(GRID)
axes[0, 0].set_title("torque at every 10 ms step", loc="left", fontsize=10, color=INK, pad=24)
axes[0, 1].set_title(f"after a {args.cut:g} Hz low-pass filter", loc="left", fontsize=10, color=INK, pad=24)
axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.22), fontsize=8.5, frameon=False, ncol=len(labels) + 2, borderaxespad=0)
for a_ in axes[-1]:
    a_.set_xlabel("time [s]", color=MUTED)
    a_.set_xlim(args.t0, min(args.t1, t[-1]))
fig.suptitle("policy torques vs paired torque (values in the titles are in the order of the legend)", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
fig.savefig(args.png, dpi=140)
print(f"saved {args.png}")
