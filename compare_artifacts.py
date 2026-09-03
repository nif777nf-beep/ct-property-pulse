#!/usr/bin/env python
"""
Compare the CPU and GPU artifact sets and decide whether they agree.

Why this exists instead of a hash
---------------------------------
The first version of this project compared runs by SHA-256 over the rounded
output tables. That was wrong, and it took a real run to find out why.

A GPU reduction sums in a different order than a serial CPU one. Floating-point
addition is not associative, so `mean` can differ in the last bit - measured here
at 5.8e-11 absolute, 2.5e-16 relative, which is float64 epsilon. The numbers are
equal to every digit anyone would print.

But `round(x, 2)` is a cliff. A value sitting a hair either side of a .005
boundary rounds to a different cent, the CSV string changes, and the hash
diverges completely. So a bit-exact comparison reports "the GPU produced
different results" when what actually happened is that the GPU produced the same
results, computed in a different order.

Bit-identical is the wrong bar for floating point. The right bar is: same rows,
same keys, same integer counts exactly, and floats agreeing within a tolerance
you state out loud. That is what this script checks - and it prints the worst
deviation it found, so the claim is backed by a number rather than a boolean.

    python compare_artifacts.py artifacts_cpu artifacts

Exit code 0 = the runs agree. 1 = a material difference.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

# Keys that identify a row, so both frames can be aligned before comparing.
KEY_CANDIDATES = ["town", "year", "propertytype", "street", "ym"]


def sort_key(df: pd.DataFrame) -> "list[str]":
    return [c for c in KEY_CANDIDATES if c in df.columns]


def compare_frame(a: pd.DataFrame, b: pd.DataFrame, name: str,
                  rtol: float, atol: float) -> "tuple[bool, list[str]]":
    problems: "list[str]" = []
    notes: "list[str]" = []

    if list(a.columns) != list(b.columns):
        problems.append(f"column sets differ: cpu={list(a.columns)} gpu={list(b.columns)}")
        return False, problems

    if a.shape != b.shape:
        problems.append(f"shape differs: cpu={a.shape} gpu={b.shape}")
        return False, problems

    key = sort_key(a)
    if key:
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)
        for k in key:
            if not a[k].astype(str).equals(b[k].astype(str)):
                problems.append(f"key column '{k}' differs - the rows are not the same rows")
                return False, problems

    worst_col, worst_rel, worst_abs = None, 0.0, 0.0

    for col in a.columns:
        if col in key:
            continue
        x, y = a[col], b[col]

        # Missing-value pattern must match exactly, always.
        xn, yn = x.isna(), y.isna()
        if not xn.equals(yn):
            problems.append(f"'{col}': NaN pattern differs in {int((xn != yn).sum())} rows")
            continue
        m = ~(xn | yn)

        if x.dtype.kind in "iu" and y.dtype.kind in "iu":
            # Counts are exact. No tolerance for these.
            nd = int((x[m] != y[m]).sum())
            if nd:
                problems.append(f"'{col}': integer column differs in {nd} rows (must be exact)")
            continue

        if x.dtype.kind == "f" and y.dtype.kind == "f":
            xv = x[m].astype(float).to_numpy()
            yv = y[m].astype(float).to_numpy()
            if xv.size == 0:
                continue
            diff = np.abs(xv - yv)
            denom = np.maximum(np.abs(xv), 1e-300)
            rel = diff / denom
            if diff.max() > worst_abs:
                worst_abs, worst_rel, worst_col = diff.max(), rel.max(), col
            if not np.allclose(xv, yv, rtol=rtol, atol=atol, equal_nan=True):
                n_bad = int((~np.isclose(xv, yv, rtol=rtol, atol=atol)).sum())
                problems.append(
                    f"'{col}': {n_bad} values outside tolerance "
                    f"(max abs {diff.max():.6g}, max rel {rel.max():.3g})"
                )
            elif diff.max() > 0:
                n_diff = int((diff > 0).sum())
                notes.append(
                    f"    {col}: {n_diff} values differ within tolerance "
                    f"(max abs {diff.max():.3g}, max rel {rel.max():.3g})"
                )
            continue

        # Everything else compared as text.
        nd = int((x[m].astype(str) != y[m].astype(str)).sum())
        if nd:
            problems.append(f"'{col}': differs in {nd} rows")

    status = "AGREE" if not problems else "DIFFER"
    print(f"  [{status}] {name}  ({a.shape[0]:,} rows x {a.shape[1]} cols)")
    for n in notes:
        print(n)
    for p in problems:
        print(f"    ! {p}")
    if worst_col and not problems:
        print(f"    worst float deviation: {worst_col} "
              f"({worst_abs:.3g} abs, {worst_rel:.3g} rel)")

    return not problems, problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cpu_dir", nargs="?", default="artifacts_cpu")
    ap.add_argument("gpu_dir", nargs="?", default="artifacts")
    # 1e-9 relative is ~7 orders of magnitude looser than float64 epsilon and
    # ~7 orders tighter than a cent on a million-dollar house. A real logic bug
    # cannot hide in that gap.
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-6)
    args = ap.parse_args()

    for d in (args.cpu_dir, args.gpu_dir):
        if not os.path.isdir(d):
            sys.exit(f"Not a directory: {d}")

    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.cpu_dir, "*.parquet")))
    if not files:
        sys.exit(f"No parquet files in {args.cpu_dir}")

    print(f"Comparing {args.cpu_dir} (CPU) vs {args.gpu_dir} (GPU)")
    print(f"Float tolerance: rtol={args.rtol:g}, atol={args.atol:g}")
    print(f"Integer columns and NaN patterns must match exactly.\n")

    all_ok = True
    checked = 0
    for f in files:
        gpu_path = os.path.join(args.gpu_dir, f)
        if not os.path.exists(gpu_path):
            print(f"  [MISSING] {f} - not present in {args.gpu_dir}")
            all_ok = False
            continue
        a = pd.read_parquet(os.path.join(args.cpu_dir, f))
        b = pd.read_parquet(gpu_path)
        ok, _ = compare_frame(a, b, f, args.rtol, args.atol)
        all_ok &= ok
        checked += 1

    print()
    if all_ok:
        print(f"PASS - {checked} tables agree within tolerance.")
        print("Any differences shown above are floating-point reduction-order effects,")
        print("not logic differences. Bit-identical is the wrong bar for float64.")
        sys.exit(0)
    else:
        print("FAIL - a material difference was found. Do not report timings until")
        print("this is understood: a speedup that changes the answer is not a speedup.")
        sys.exit(1)


if __name__ == "__main__":
    main()
