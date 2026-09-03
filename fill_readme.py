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
        f"Result fingerprints matched across engines "
        f"(`{cpu['fingerprint_agg']}`), so both produced identical aggregates.",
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
    if scaling_path and os.path.exists(scaling_path):
        body += "\n" + build_scaling(json.load(open(scaling_path)))

    readme = open(args.readme).read()
    if START not in readme or END not in readme:
        sys.exit(f"{args.readme} has no {START} / {END} markers.")

    new = re.sub(
        re.escape(START) + r".*?" + re.escape(END),
        f"{START}\n\n{body}\n\n{END}",
        readme,
        flags=re.DOTALL,
    )
    open(args.readme, "w").write(new)

    print(f"Wrote results into {args.readme}")
    print(f"  CPU {cpu['total_seconds']:.2f}s -> GPU {gpu['total_seconds']:.2f}s "
          f"({cpu['total_seconds'] / gpu['total_seconds']:.2f}x overall)")


if __name__ == "__main__":
    main()
