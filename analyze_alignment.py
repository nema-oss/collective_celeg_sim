#!/usr/bin/env python3
"""
Analyze a single simulation run and save its mean alignment (A).

Same metric as evaluate_last_run.py:
    a(t) = cos(theta_1 - theta_2),   A = mean_t a(t)

Usage:
    python3 analyze_alignment.py --run-dir lambda_exps_compound/lambda_0.30/run_4
    python3 analyze_alignment.py --run-dir ... --burn-in 0.1

Writes:
    <run-dir>/alignment_summary.npz
        lambda_value, alignment_mean, alignment_std, n_frames, burn_in
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def load_angles(path, expected_agents=None):
    """Return headings with shape (n_steps, n_agents)."""
    with open(path, "rb") as f:
        n_steps, n_agents = map(int, np.fromfile(f, dtype=np.int32, count=2))
        if expected_agents is not None and n_agents != expected_agents:
            raise ValueError(f"{path}: worm_count={n_agents}, expected {expected_agents}")
        flat = np.fromfile(f, dtype=np.float32, count=n_steps * n_agents * 3)
    if flat.size != n_steps * n_agents * 3:
        raise ValueError(f"{path}: truncated file")
    return flat.reshape(n_steps, n_agents, 3)[:, :, 2].astype(float)

def mean_alignment(th):
    """Mean cos(theta_i - theta_j) over all agent pairs and all steps."""
    i, j = np.triu_indices(th.shape[1], k=1)
    return float(np.cos(th[:, i] - th[:, j]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--burn-in", type=float, default=0.0,
                    help="fraction of the run to discard at the start (default 0)")
    ap.add_argument("--out-name", default="alignment_summary.npz")
    ap.add_argument("--lambda-value", type=float, default=None,
                    help="lambda used for this run (default: parsed from the parent "
                         "folder name lambda_X.XX; the JSON value is NOT reliable)")
    args = ap.parse_args()

    run_dir = args.run_dir

    th = load_angles(run_dir / "positions_b.dat")
    A = mean_alignment(th)
    out_path = run_dir / args.out_name
    lam = args.lambda_value
    if lam is None:
        parent = run_dir.resolve().parent.name          # e.g. "lambda_1.00"
        if not parent.startswith("lambda_"):
            raise SystemExit(f"Can't infer lambda from '{parent}'; pass --lambda-value")
        lam = float(parent.split("_", 1)[1])
    np.savez(
        out_path,
        lambda_value=lam,
        alignment_mean=A,
        n_frames=len(th),
        burn_in=args.burn_in,
    )
    print(f"Wrote {out_path}  lambda={lam}  A={A:+.4f}")


if __name__ == "__main__":
    main()
