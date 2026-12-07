"""Export the training curves of the four-variant runs from Weights and Biases to one small CSV (for the comparison plot).

  uv run python scripts/wandb_export.py rajagopal-forcebody [--match _flat_v2_s] [--every 10] [--csv out/curves_flat_v2.csv]
Prints the logged keys of the first run, then writes a long table: run, iter, wall time [s], and every scalar below.
"""
import argparse
import re

import pandas as pd
import wandb

ap = argparse.ArgumentParser()
ap.add_argument("path", help="ENTITY/PROJECT (or PROJECT with the default entity)")
ap.add_argument("--match", default="_flat_v2_s", help="regex on the run name")
ap.add_argument("--every", type=int, default=10, help="keep every k-th iteration")
ap.add_argument("--csv", default="out/curves_flat_v2.csv")
args = ap.parse_args()
KEEP = re.compile(r"^(Training/|Episode/|/track/|Performance/|Loss/|Policy/|_step$|_runtime$|train/|Train/|Perf/)")
api = wandb.Api(timeout=60)
runs = [r for r in api.runs(args.path) if re.search(args.match, r.name)]
print(f"{len(runs)} runs: " + ", ".join(sorted(r.name for r in runs)))
rows = []
for i, r in enumerate(sorted(runs, key=lambda r: r.name)):
    h = pd.DataFrame(list(r.scan_history(page_size=2000)))
    if i == 0:
        print("keys:", sorted(h.columns))
    h = h[[c for c in h.columns if KEEP.search(c)]].dropna(how="all", subset=[c for c in h.columns if not c.startswith("_")])
    h = h.iloc[:: args.every].copy()
    h.insert(0, "run", r.name)
    rows.append(h)
    print(f"  {r.name}: {len(h)} rows, state {r.state}, runtime {r.summary.get('_runtime', float('nan')) / 3600:.2f} h")
df = pd.concat(rows, ignore_index=True)
df.to_csv(args.csv, index=False)
print(f"wrote {args.csv}: {len(df)} rows x {df.shape[1]} columns, {df.memory_usage().sum() / 1e6:.1f} MB in memory")
