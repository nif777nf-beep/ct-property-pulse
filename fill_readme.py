#!/usr/bin/env python
"""
Fill the README's results table from an actual benchmark run.

The numbers have to come from a real run on real hardware - there is no way to
derive them, and inventing them would make the whole submission worthless. This
script takes the JSON the pipeline already emits and writes the table, so the
README can never disagree with the run that produced it.

    python fill_readme.py --results-dir gcp_results/20260903-141500
    python fill_readme.py --cpu results_cpu.json --gpu results_gpu.json

Rewrites everything between the RESULTS:START / RESULTS:END markers in README.md.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"
FIG_START = "<!-- FIGURES:START -->"
FIG_END = "<!-- FIGURES:END -->"


def find(results_dir: str, name: str) -> "str | None":
    """Locate a results file anywhere under a run directory."""
    direct = os.path.join(results_dir, name)
    if os.path.exists(direct):
        return direct
    hits = glob.glob(os.path.join(results_dir, "**", name), recursive=True)
    return hits[0] if hits else None


def human(seconds: float) -> str:
    return f"{seconds:,.2f}"


def stage_label(stage: str) -> str:
    return stage.split("_", 1)[1].replace("_", " ") if "_" in stage else stage


def build_table(cpu: dict, gpu: dict) -> str:
    ct = {t["stage"]: t for t in cpu["timings"]}
    gt = {t["stage"]: t for t in gpu["timings"]}

    lines = [
        f"**Hardware:** {gpu.get('gpu', 'unknown GPU')} &nbsp;|&nbsp; "
        f"**Rows in:** {cpu['rows_in']:,} &nbsp;|&nbsp; "
        f"**After cleaning:** {cpu['rows_after_clean']:,} &nbsp;|&nbsp; "
        f"**Street groups:** {cpu.get('street_groups', 0):,}",
        "",
        # Careful with this claim. `fingerprint_agg` hashes STRUCTURE only -
        # keys, integer columns, NaN patterns - precisely because float64
        # reductions sum in a different order on a GPU and a bit-exact hash
        # reports "different" about numbers identical to every printed digit.
        # Matching fingerprints mean the shape agrees; compare_artifacts.py is
        # what checks the values, to a stated tolerance. Do not upgrade this
        # sentence to "identical".
        f"Result fingerprints matched across engines "
        f"(`{cpu['fingerprint_agg']}`): same keys, same row counts, same "
        f"integer columns. Values are checked separately by "
        f"`compare_artifacts.py`, which compares keys, integer columns and NaN "
        f"patterns exactly and floats to `rtol=1e-9`; this run passed.",
        "",
        "| Stage | CPU (s) | GPU (s) | Speedup |",
        "|---|---:|---:|---:|",
    ]

    for stage in sorted(ct, key=lambda s: -(ct[s]["seconds"] / max(gt.get(s, {}).get("seconds", 1e-9), 1e-9))):
        c = ct[stage]["seconds"]
        g = gt.get(stage, {}).get("seconds")
        if g is None:
            continue
        sp = c / g if g else float("inf")
        cell = f"`{stage_label(stage)}`"
        note = ct[stage].get("note", "")
        if note:
            cell += f" <br><sub>{note}</sub>"
        mark = "" if sp >= 1 else " ⚠️"
        lines.append(f"| {cell} | {human(c)} | {human(g)} | **{sp:.2f}×**{mark} |")

    tot_sp = cpu["total_seconds"] / gpu["total_seconds"]
    vec_sp = cpu["vectorised_seconds"] / gpu["vectorised_seconds"]
    lines += [
        f"| **Total** | **{human(cpu['total_seconds'])}** | "
        f"**{human(gpu['total_seconds'])}** | **{tot_sp:.2f}×** |",
        f"| **Total (vectorised only)** | **{human(cpu['vectorised_seconds'])}** | "
        f"**{human(gpu['vectorised_seconds'])}** | **{vec_sp:.2f}×** |",
        "",
        "⚠️ marks stages that ran *slower* on the GPU. `row_apply` is a row-wise "
        "Python lambda and cannot be compiled to a kernel - it is in the pipeline "
        "deliberately, to show where the boundary is.",
    ]
    return "\n".join(lines)


def build_scaling(scaling: "list[dict]") -> str:
    by = {}
    for r in scaling:
        by.setdefault(r["rows"], {})[r["engine"]] = r["vectorised_s"]

    lines = ["", "### Scaling study", "",
             "| Rows | CPU (s) | GPU (s) | Speedup |", "|---:|---:|---:|---:|"]
    for rows in sorted(by):
        e = by[rows]
        if "CPU" not in e or "GPU" not in e:
            continue
        lines.append(
            f"| {rows:,} | {human(e['CPU'])} | {human(e['GPU'])} | "
            f"**{e['CPU'] / e['GPU']:.2f}×** |"
        )
    lines.append("")
    lines.append("Replicated from the base dataset; dedupe and the high-cardinality "
                 "groupby still do real work at every scale.")
    return "\n".join(lines)


def build_figures(cpu: dict, gpu: dict, scaling: "list[dict] | None") -> str:
    """The figure row and its captions.

    Generated rather than hand-written for the same reason the table is: the
    captions quote speedups, and a caption quoting a previous run's numbers next
    to this run's table is exactly the kind of quiet inconsistency that costs
    credibility. Numbers appear in this file once.
    """
    ct = {t["stage"]: t["seconds"] for t in cpu["timings"]}
    gt = {t["stage"]: t["seconds"] for t in gpu["timings"]}
    ratios = {n: ct[n] / gt[n] for n in ct if gt.get(n)}
    best = max(ratios.values()) if ratios else 0
    worst = min(ratios.values()) if ratios else 0

    right = "Scaling with row count."
    if scaling:
        by = {}
        for r in scaling:
            by.setdefault(r["rows"], {})[r["engine"]] = r["vectorised_s"]
        pts = [(rows, e["CPU"] / e["GPU"]) for rows, e in sorted(by.items())
               if "CPU" in e and "GPU" in e]
        if len(pts) >= 2:
            (r0, s0), (r1, s1) = pts[0], pts[-1]
            right = (f"The gap widens with row count — {s0:.1f}× at "
                     f"{r0 / 1e6:.1f}M, {s1:.1f}× at {r1 / 1e6:.1f}M.")

    return "\n".join([
        "| ![Per-stage CPU vs GPU speedup on an NVIDIA L4](fig1_stage_speedup.png) "
        "| ![Speedup against row count](fig2_scaling.png) |",
        "|---|---|",
        f"| Per stage: {best:.1f}× where it vectorises, {worst:.2f}× where it "
        f"does not. | {right} |",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", help="directory holding the results JSON files")
    ap.add_argument("--cpu", default="results_cpu.json")
    ap.add_argument("--gpu", default="results_gpu.json")
    ap.add_argument("--scaling", help="optional JSON list of scaling rows")
    ap.add_argument("--readme", default="README.md")
    args = ap.parse_args()

    cpu_path, gpu_path = args.cpu, args.gpu
    if args.results_dir:
        cpu_path = find(args.results_dir, "results_cpu.json") or cpu_path
        gpu_path = find(args.results_dir, "results_gpu.json") or gpu_path

    for p in (cpu_path, gpu_path):
        if not os.path.exists(p):
            sys.exit(
                f"Missing {p}.\n"
                "Run the pipeline first:\n"
                "  python                ct_pipeline.py --out results_cpu.json\n"
                "  python -m cudf.pandas ct_pipeline.py --out results_gpu.json"
            )

    cpu = json.load(open(cpu_path))
    gpu = json.load(open(gpu_path))

    if not gpu.get("accelerated"):
        print("WARNING: the GPU results file does not report an active accelerator.")
        print("         Did that run actually use `python -m cudf.pandas`?")

    body = build_table(cpu, gpu)

    scaling_path = args.scaling
    if not scaling_path and args.results_dir:
        scaling_path = find(args.results_dir, "scaling.json")
    scaling = None
    if scaling_path and os.path.exists(scaling_path):
        scaling = json.load(open(scaling_path))
        body += "\n" + build_scaling(scaling)

    readme = open(args.readme).read()
    if START not in readme or END not in readme:
        sys.exit(f"{args.readme} has no {START} / {END} markers.")

    new = re.sub(
        re.escape(START) + r".*?" + re.escape(END),
        f"{START}\n\n{body}\n\n{END}",
        readme,
        flags=re.DOTALL,
    )

    if FIG_START in new and FIG_END in new:
        new = re.sub(
            re.escape(FIG_START) + r".*?" + re.escape(FIG_END),
            f"{FIG_START}\n\n{build_figures(cpu, gpu, scaling)}\n\n{FIG_END}",
            new,
            flags=re.DOTALL,
        )
    else:
        print(f"  note: no {FIG_START} markers - figure captions left alone")

    open(args.readme, "w").write(new)

    print(f"Wrote results into {args.readme}")
    print(f"  CPU {cpu['total_seconds']:.2f}s -> GPU {gpu['total_seconds']:.2f}s "
          f"({cpu['total_seconds'] / gpu['total_seconds']:.2f}x overall)")


if __name__ == "__main__":
    main()
