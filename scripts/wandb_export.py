"""Export the training curves of the four-variant runs from Weights and Biases to one small CSV (for the comparison plot).

  uv run python scripts/wandb_export.py rajagopal-forcebody [--match _flat_v2_s] [--every 10] [--csv out/curves_flat_v2.csv]
Prints the logged keys of the first run, then writes a long table: run, _step, _runtime and every training scalar.
No pandas: only wandb and the standard library.
"""
import argparse
import csv
import re

import wandb

ap = argparse.ArgumentParser()
ap.add_argument("path", help="ENTITY/PROJECT (or PROJECT with the default entity)")
ap.add_argument("--match", default="_flat_v2_s", help="regex on the run name")
ap.add_argument("--every", type=int, default=10, help="keep every k-th logged row")
ap.add_argument("--csv", default="out/curves_flat_v2.csv")
args = ap.parse_args()
KEEP = re.compile(r"^(Training/|Episode/|/track/|Performance/|Loss/|Policy/|_step$|_runtime$|train/|Train/|Perf/)")
api = wandb.Api(timeout=60)
runs = sorted((r for r in api.runs(args.path) if re.search(args.match, r.name)), key=lambda r: r.name)
print(f"{len(runs)} runs: " + ", ".join(r.name for r in runs))
rows, cols = [], set()
for i, r in enumerate(runs):
    n = 0
    for k, row in enumerate(r.scan_history(page_size=2000)):
        if i == 0 and k == 0:
            print("keys of the first row:", sorted(row))
        if k % args.every:
            continue
        keep = {c: v for c, v in row.items() if KEEP.search(c) and isinstance(v, (int, float))}
        if not any(not c.startswith("_") for c in keep):
            continue
        keep["run"] = r.name
        cols.update(keep)
        rows.append(keep)
        n += 1
    rt = r.summary.get("_runtime")
    print(f"  {r.name}: {n} rows, state {r.state}, runtime " + (f"{rt / 3600:.2f} h" if isinstance(rt, (int, float)) else "?"))
order = ["run", "_step", "_runtime"] + sorted(c for c in cols if c not in ("run", "_step", "_runtime"))
with open(args.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[c for c in order if c in cols])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {args.csv}: {len(rows)} rows x {len(cols)} columns")
