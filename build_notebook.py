#!/usr/bin/env python
"""Assemble the CT Property Pulse notebooks from the module files, so nothing drifts.

Two targets, one source of truth for the pipeline code:

  colab       -> CT_Property_Pulse.ipynb            (free Colab, T4)
  enterprise  -> CT_Property_Pulse_Enterprise.ipynb (Colab Enterprise, L4, GCS)

    python build_notebook.py            # builds both
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip("\n").splitlines(True)}


def writefile_cell(filename):
    body = (HERE / filename).read_text()
    return code(f"%%writefile {filename}\n" + body)


# ==========================================================================
# Shared cells
# ==========================================================================

DATA_INTRO = """
## 1. Get the data

Two datasets from the [Connecticut Open Data Portal](https://data.ct.gov):

| Dataset | ID | Rows |
|---|---|---|
| Real Estate Sales 2001-2024 | `5mzw-sjtu` | ~1,189,000 |
| Mill Rates FY2014-2026 | `emyx-j53e` | ~5,100 |

The download is deliberately kept out of the benchmark - network time is not compute time.
"""

PIPELINE_INTRO = """
## 2. The pipeline

Read this file with one question in mind: **where is the GPU code?**

There isn't any. It is ordinary pandas - `read_parquet`, `.str.replace`, `groupby`,
`merge`, `quantile`. That is the whole point. The accelerator swaps a GPU-backed
implementation in underneath pandas at import time, so the same source runs on either
engine.

Twelve stages, each timed separately, because a single end-to-end number would hide
the interesting part: **some stages accelerate enormously and some do not accelerate
at all**, and knowing which is which is the actual skill.
"""

CORRECTNESS_INTRO = """
### Correctness first

A speedup that changes the answer is not a speedup. So nothing below is worth reading
until the two runs are shown to agree.

**But "agree" needs defining, and my first attempt got it wrong.** The original check
hashed the rounded output tables and required the hashes to match. On the first real run
it failed - and the failure was the check's fault, not the pipeline's.

A GPU reduction sums in a different order than a serial CPU one, and floating-point
addition is not associative. The measured disagreement was **5.8e-11 absolute, 2.5e-16
relative** - float64 epsilon, in 10 of 4,497 rows of one column. Every digit anyone
would ever print is identical. But `round(x, 2)` is a cliff: a value a hair either side
of a half-cent boundary rounds differently, the string changes, and the hash diverges
completely.

Bit-identical is simply the wrong bar for floating point. The right bar is:

- **same rows, same keys** - exact
- **integer columns** (counts) - exact, no tolerance
- **NaN patterns** - exact
- **float columns** - within a stated tolerance, with the worst deviation reported

`rtol=1e-9` is about seven orders of magnitude looser than float64 epsilon and seven
orders tighter than one cent on a million-dollar house. A real logic bug cannot hide in
that gap.
"""

CORRECTNESS_CODE = """
import json

cpu = json.load(open("results_cpu.json"))
gpu = json.load(open("results_gpu.json"))

print(f"CPU engine : {cpu['engine']}")
print(f"GPU engine : {gpu['engine']}  ({gpu['gpu']})")
print(f"Rows in    : {cpu['rows_in']:,}  ->  after cleaning: {cpu['rows_after_clean']:,}")
print(f"Aggregate rows: {cpu['agg_rows']:,} | street groups: {cpu['street_groups']:,}")
print()

# Structural fingerprints: same rows, same counts. Exact by construction -
# these hash only keys and integer columns, never floats.
for key in ["fingerprint_agg", "fingerprint_ranks"]:
    match = cpu[key] == gpu[key]
    print(f"{key:20} CPU={cpu[key]}  GPU={gpu[key]}  {'MATCH' if match else 'MISMATCH'}")

assert cpu["fingerprint_agg"] == gpu["fingerprint_agg"], "row structure differs"
assert cpu["fingerprint_ranks"] == gpu["fingerprint_ranks"], "ranking structure differs"
print()
"""

COMPARE_CODE = """
# Value comparison: a stated tolerance and a measured deviation, not a boolean.
# Exits non-zero on a material difference, so check=True halts the notebook.
import subprocess, sys
subprocess.run([sys.executable, "compare_artifacts.py", "artifacts_cpu", "artifacts"],
               check=True)
"""

TIMINGS_CODE = """
import pandas as pd

t = (pd.DataFrame(cpu["timings"]).rename(columns={"seconds": "cpu_s"})
     .merge(pd.DataFrame(gpu["timings"]).rename(columns={"seconds": "gpu_s"}),
            on=["stage", "note"], how="outer"))
t["speedup"] = t["cpu_s"] / t["gpu_s"]
t = t.sort_values("speedup", ascending=False).reset_index(drop=True)

print(f"Total           CPU {cpu['total_seconds']:7.2f}s   GPU {gpu['total_seconds']:7.2f}s"
      f"   {cpu['total_seconds']/gpu['total_seconds']:5.1f}x")
print(f"Vectorised only CPU {cpu['vectorised_seconds']:7.2f}s   GPU {gpu['vectorised_seconds']:7.2f}s"
      f"   {cpu['vectorised_seconds']/gpu['vectorised_seconds']:5.1f}x")
print()
t
"""

STYLE_INTRO = """
### Chart style

One shared style block so every figure below is consistent, colourblind-safe, and
readable in a screenshot. Two series only ever means blue and orange; the parity
chart uses blue/red as a diverging pair around 1x.
"""

STYLE_CODE = """
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SURFACE   = "#fcfcfb"
INK       = "#0b0b0b"
INK_2     = "#52514e"
MUTED     = "#898781"
GRID      = "#e1e0d9"
BASELINE  = "#c3c2b7"

BLUE      = "#2a78d6"   # series 1
ORANGE    = "#eb6834"   # series 2
AQUA      = "#1baf7a"   # series 3
YELLOW    = "#eda100"   # series 4
MAGENTA   = "#e87ba4"   # series 5
RED       = "#e34948"   # diverging negative pole

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": BASELINE,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 14, "font.size": 10, "figure.dpi": 130,
    "lines.linewidth": 2, "lines.markersize": 8,
})

def title(ax, text, subtitle=None):
    if subtitle:
        ax.set_title(text, pad=30)
        ax.text(0, 1.012, subtitle, transform=ax.transAxes,
                fontsize=9.5, color=INK_2, va="bottom")
    else:
        ax.set_title(text, pad=12)

def place_labels(ax, entries, x, min_gap_frac=0.055):
    \"\"\"Direct-label series at the right edge without letting labels collide.

    entries: list of (y_value, text, color).
    \"\"\"
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    entries = sorted(entries, key=lambda e: e[0])
    ys = [e[0] for e in entries]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap:
            ys[i] = ys[i - 1] + gap
    overflow = ys[-1] - hi
    if overflow > 0:
        ys = [y - overflow for y in ys]
    for (_, text, color), y in zip(entries, ys):
        ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points",
                    color=color, fontsize=9.5, fontweight="bold",
                    va="center", annotation_clip=False)
"""

FIG1_CODE = """
# FIGURE 1 - per-stage speedup. One series; blue above parity, red below.
d = t.dropna(subset=["speedup"]).sort_values("speedup")
labels = [s.split("_", 1)[1].replace("_", " ") for s in d["stage"]]
colors = [BLUE if v >= 1 else RED for v in d["speedup"]]

fig, ax = plt.subplots(figsize=(8.4, 5.2))
bars = ax.barh(labels, d["speedup"], color=colors, height=0.62, zorder=3)
ax.axvline(1, color=BASELINE, lw=1.5, zorder=2)
ax.text(1, len(labels) - 0.35, " parity", color=MUTED, fontsize=9, va="center")

for bar, v in zip(bars, d["speedup"]):
    # Two decimals near parity, where 0.95 and 1.0 are a meaningful difference.
    label = f"{v:.2f}x" if v < 2 else f"{v:.1f}x"
    ax.text(bar.get_width() * 1.06, bar.get_y() + bar.get_height() / 2,
            label, va="center", fontsize=9.5,
            color=INK if v >= 1 else RED, fontweight="bold")

ax.set_xscale("log")
ax.set_xlim(min(0.5, d["speedup"].min() * 0.7), d["speedup"].max() * 2.2)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
ax.grid(axis="y", visible=False)
ax.set_xlabel("GPU speedup vs CPU pandas (log scale)")
title(ax, "Which stages the GPU actually accelerates",
      f"{cpu['rows_in']:,} rows | {gpu['gpu']} | bars left of parity ran faster on CPU")
plt.tight_layout(); plt.savefig("fig1_stage_speedup.png", bbox_inches="tight"); plt.show()
"""

FIG2_CODE = """
# FIGURE 2 - runtime vs dataset size. Two series, both direct-labelled.
piv = scaling.pivot(index="rows", columns="engine", values="vectorised_s")
NAMES = {"CPU": "CPU pandas", "GPU": "cuDF (GPU)"}

fig, ax = plt.subplots(figsize=(8.4, 5.0))
for name, color in [("CPU", BLUE), ("GPU", ORANGE)]:
    ax.plot(piv.index, piv[name], color=color, marker="o", zorder=3,
            markeredgecolor=SURFACE, markeredgewidth=2, label=NAMES[name])

place_labels(ax, [(piv[n].iloc[-1], NAMES[n], c)
                  for n, c in [("CPU", BLUE), ("GPU", ORANGE)]], piv.index[-1])

ax.set_xlabel("Rows processed")
ax.set_ylabel("Pipeline seconds (vectorised stages)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1e6:.1f}M"))
ax.set_xlim(right=piv.index.max() * 1.22)
ax.legend(frameon=False, loc="upper left")
title(ax, "The gap widens with volume",
      "Same source file, two engines. Row-wise apply excluded - it cannot run on GPU.")
plt.tight_layout(); plt.savefig("fig2_scaling.png", bbox_inches="tight"); plt.show()

best = scaling.pivot(index="rows", columns="engine", values="vectorised_s")
best["speedup"] = best["CPU"] / best["GPU"]
print(best.round(2))
"""

FIG3_CODE = """
# FIGURE 3 - median price trajectory for the busiest towns.
ty = pd.read_parquet("artifacts/town_year.parquet")
ranks = pd.read_parquet("artifacts/ranks.parquet")

top5 = ranks.sort_values("sales", ascending=False).head(5)["town"].tolist()
series = (ty[ty["town"].isin(top5)]
          .groupby(["town", "year"])["median_price"].median().reset_index())

fig, ax = plt.subplots(figsize=(8.6, 5.2))
ends = []
for (town, color) in zip(top5, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]):
    s = series[series["town"] == town].sort_values("year")
    if s.empty:
        continue
    ax.plot(s["year"], s["median_price"], color=color, zorder=3, label=town.title())
    ends.append((s["median_price"].iloc[-1], town.title(), color))

ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v/1000:,.0f}k"))
ax.set_xlabel("Year"); ax.set_ylabel("Median sale price")
ax.set_xlim(right=series["year"].max() + 4)
place_labels(ax, ends, series["year"].max())
ax.legend(frameon=False, loc="upper left", ncols=2)
title(ax, "Median sale price, busiest Connecticut towns",
      "Arms-length sales only; foreclosures and family transfers excluded")
plt.tight_layout(); plt.savefig("fig3_town_trends.png", bbox_inches="tight"); plt.show()
"""

GEMMA_INTRO = """
## Gemma: turning the aggregates into something a resident can read

The pipeline produces a table. A table is not an answer for the person who wants to
know what their town looks like. So the last stage hands the **computed figures** -
never the raw data - to Gemma and asks for three sentences of plain English.

The split is the design:

- **cuDF does the arithmetic.** A million rows, 169 towns, 24 years.
- **Gemma does the explaining.** A dozen numbers, one paragraph.

Language models are unreliable at the first job and good at the second. Asking Gemma
to compute a median over a million rows would be both slow and wrong.

**And then we check its work.** `verify_brief` extracts every number from the generated
text and asserts it appears in the fact sheet we supplied. A brief containing an
invented figure is rejected rather than published. This is the part that makes the
output usable for civic data, where a hallucinated tax figure is worse than no output.
"""

BRIEFS_DISPLAY = """
import json
from IPython.display import Markdown, display

briefs = json.load(open("briefs.json"))
n_ok = sum(b["grounded"] for b in briefs)
n_inv = sum(1 for b in briefs if b["unexplained_numbers"])
n_mis = sum(1 for b in briefs if b.get("misused_numbers"))

display(Markdown(
    f"**{n_ok} of {len(briefs)} briefs passed verification.** "
    f"{n_inv} contained an invented figure; {n_mis} contained one of our own "
    f"figures in the wrong unit \u2014 a real number attached to the wrong "
    f"concept, which is the failure mode a traceability check cannot see."
))

for b in briefs:
    if b["grounded"]:
        badge = "PASS"
    else:
        why = []
        if b["unexplained_numbers"]:
            why.append(f"not ours: {b['unexplained_numbers']}")
        if b.get("misused_numbers"):
            why.append(f"wrong unit: {b['misused_numbers']}")
        badge = "REJECTED - " + "; ".join(why)
    f = b["facts"]
    display(Markdown(
        f"### {f['town']} &nbsp;<sub>`{badge}`</sub>\\n"
        f"{b['brief']}\\n\\n"
        f"<sub>Source figures: median ${f['median_price']:,} &middot; "
        f"{f['sales_count']:,} sales &middot; mill rate {f['mill_rate']} &middot; "
        f"est. tax ${f['est_annual_tax']:,}</sub>"
    ))
"""

HF_LOGIN = """
# Gemma is gated: accept the licence once at
# https://huggingface.co/google/gemma-3-1b-it, then supply a read token.
#
# This resolves a token three ways so the same notebook works interactively AND
# headlessly (a `gcloud colab executions` run has no one to type into a prompt):
#   1. HF_TOKEN environment variable
#   2. Secret Manager secret named `hf-token`  <- what the CLI run uses
#   3. interactive prompt
import os
from huggingface_hub import login


def resolve_hf_token():
    if os.environ.get("HF_TOKEN"):
        print("Using HF_TOKEN from the environment.")
        return os.environ["HF_TOKEN"]
    # Secret Manager over plain REST, deliberately.
    #
    # `google-cloud-secret-manager` is NOT installed on the Colab Enterprise
    # runtime - a headless run died here with ImportError after 28 minutes of
    # perfectly good GPU work. Pip-installing it mid-notebook would fix the
    # import but risks pulling a different protobuf/grpc under the RAPIDS stack
    # that is already loaded, which is a worse failure and a slower one to find.
    #
    # `google.auth` is always present (google-cloud-storage depends on it, and
    # section 10 needs that), so authorise a session with it and call the REST
    # endpoint directly. No new dependency, nothing to conflict.
    try:
        import base64
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        creds, project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"])
        # google.auth.default() can return project=None depending on how the
        # runtime is credentialed, which would quietly build a URL containing
        # "projects/None" and fail as a 403 that looks like a permissions
        # problem. Pin it down before building the URL.
        project = (project
                   or globals().get("project_id")
                   or os.environ.get("GOOGLE_CLOUD_PROJECT")
                   or os.environ.get("CLOUD_ML_PROJECT_ID"))
        if not project:
            raise RuntimeError(
                "could not determine the GCP project for the Secret Manager lookup")
        resp = AuthorizedSession(creds).get(
            f"https://secretmanager.googleapis.com/v1/projects/{project}"
            "/secrets/hf-token/versions/latest:access",
            timeout=30)
        resp.raise_for_status()
        token = base64.b64decode(resp.json()["payload"]["data"]).decode().strip()
        print(f"Using hf-token from Secret Manager (project {project}).")
        return token
    except Exception as e:
        # Print the message, not just the type. "ImportError" alone cost a run.
        print(f"Secret Manager unavailable ({type(e).__name__}: {e}); falling back.")
    return None


_tok = resolve_hf_token()
if _tok:
    login(_tok)
    print("Authenticated to Hugging Face.")
else:
    # Fail fast rather than prompting when nobody is watching. A headless
    # execution that stops at an input() would sit there burning GPU-hours
    # until the execution timeout expires.
    import sys
    if not sys.stdin.isatty():
        raise RuntimeError(
            "No Hugging Face token and no interactive terminal.\\n"
            "For a headless run, store one first:\\n"
            "  printf %s 'hf_xxx' | gcloud secrets create hf-token "
            "--replication-policy=automatic --data-file=-"
        )
    from huggingface_hub import notebook_login
    notebook_login()
"""


# ==========================================================================
# Target: free Colab
# ==========================================================================

def build_colab():
    c = []
    c.append(md("""
# CT Property Pulse
### A civic-data pipeline that runs unchanged on CPU or GPU

**Google Cloud + NVIDIA learning path:** *Speed Up Data Analytics on GPUs*

This notebook takes **1.19 million Connecticut real-estate transactions (2001-2024)**
from the state's open-data portal, joins them to **municipal mill rates**, and produces
per-town market briefs - first on CPU pandas, then on the same code accelerated by
**NVIDIA cuDF**, then explained in plain English by **Gemma**.

The claim being tested is the one the learning path makes: *no code changes required*.
So the pipeline lives in a single file with **zero GPU code in it**, and we run that
one file twice:

```
python               ct_pipeline.py      # CPU pandas
python -m cudf.pandas ct_pipeline.py     # NVIDIA GPU
```

Everything else in this notebook is measurement.

**Runtime:** Colab, T4 GPU. Set **Runtime -> Change runtime type -> T4 GPU** first.
"""))

    c.append(md("## 0. Environment"))
    c.append(code("!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"))
    c.append(code("""
try:
    import cudf
    print("cudf", cudf.__version__, "already available")
except ImportError:
    !pip install -q --extra-index-url=https://pypi.nvidia.com cudf-cu12
    import cudf
    print("cudf", cudf.__version__, "installed")

import pandas as pd, numpy as np, matplotlib
print("pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)
"""))

    c.append(md(DATA_INTRO))
    c.append(writefile_cell("prepare_data.py"))
    c.append(code("""
import subprocess, sys
# check=True: a schema mismatch at the portal must stop the run here, not
# silently hand a half-empty frame to the pipeline.
subprocess.run([sys.executable, "prepare_data.py", "--data-dir", "data"], check=True)
"""))

    c.append(md(PIPELINE_INTRO))
    c.append(writefile_cell("ct_pipeline.py"))
    c.append(writefile_cell("compare_artifacts.py"))

    c.append(md("""
## 3. Benchmark: the same file, two engines

`python -m cudf.pandas` is the entire difference between these two commands.
"""))
    c.append(code("""
# subprocess, not `!python`. A `!` magic ignores the exit code, so a pipeline
# crash would scroll past and surface much later as a confusing
# FileNotFoundError on the results file. check=True stops here instead.
import subprocess, sys

def run_pipeline(*extra, engine="CPU"):
    cmd = [sys.executable]
    if engine == "GPU":
        cmd += ["-m", "cudf.pandas"]
    cmd += ["ct_pipeline.py", "--data-dir", "data", *extra]
    print(f"$ {' '.join(cmd)}\\n")
    subprocess.run(cmd, check=True)

run_pipeline("--out", "results_cpu.json", "--artifacts", "artifacts_cpu", engine="CPU")
"""))
    c.append(code("""
run_pipeline("--out", "results_gpu.json", "--artifacts", "artifacts", engine="GPU")
"""))

    c.append(md(CORRECTNESS_INTRO))
    c.append(code(CORRECTNESS_CODE))
    c.append(code(COMPARE_CODE))
    c.append(md("### Where the time went"))
    c.append(code(TIMINGS_CODE))
    c.append(md(STYLE_INTRO))
    c.append(code(STYLE_CODE))
    c.append(code(FIG1_CODE))

    c.append(md("""
## 4. Scaling study

A single dataset size tells you almost nothing - GPU work carries fixed overhead
(host-to-device transfer, kernel launch), so the interesting question is how the gap
*moves* as data grows. `--scale N` replicates the dataset N times with jittered serial
numbers, so dedupe and the high-cardinality groupby keep doing real work.

At `--scale 8` this is roughly **9.5 million rows**.
"""))
    c.append(code("""
import json, subprocess

SCALES = [1, 2, 4, 8]
rows = []

for s in SCALES:
    for engine, cmd in [("CPU", ["python"]), ("GPU", ["python", "-m", "cudf.pandas"])]:
        out = f"scale_{engine.lower()}_{s}.json"
        subprocess.run(cmd + ["ct_pipeline.py", "--data-dir", "data",
                              "--scale", str(s), "--out", out], check=True)
        r = json.load(open(out))
        rows.append({"engine": engine, "scale": s, "rows": r["rows_in"],
                     "total_s": r["total_seconds"],
                     "vectorised_s": r["vectorised_seconds"]})
        print(f"  {engine} scale={s} ({r['rows_in']:,} rows): {r['vectorised_seconds']:.2f}s")

scaling = pd.DataFrame(rows)
# fill_readme.py reads this to build the scaling table.
scaling.to_json("scaling.json", orient="records", indent=2)
scaling
"""))
    c.append(code(FIG2_CODE))

    c.append(md(GEMMA_INTRO))
    c.append(code(HF_LOGIN))
    c.append(code("!pip install -q -U transformers accelerate"))
    c.append(writefile_cell("gemma_briefs.py"))
    c.append(code("""
# subprocess, not `!python` - a `!` magic ignores the exit code, so a failure
# here would scroll past and section 10 would upload a run with briefs.json
# quietly missing. Same trap as the pipeline cells.
import subprocess, sys
subprocess.run([sys.executable, "gemma_briefs.py",
                "--artifacts", "artifacts", "--out", "briefs.json",
                "--towns", "12"], check=True)
"""))
    c.append(code(BRIEFS_DISPLAY))

    c.append(md("## 6. What the data says"))
    c.append(code(FIG3_CODE))
    c.append(md(FINDINGS_COLAB))
    return c


# ==========================================================================
# Target: Colab Enterprise
# ==========================================================================

def build_enterprise():
    c = []
    c.append(md("""
# CT Property Pulse - on Colab Enterprise
### A civic-data pipeline that runs unchanged on CPU or GPU

**Google Cloud + NVIDIA learning path:** *Speed Up Data Analytics on GPUs*
**Runtime:** Colab Enterprise, `g2-standard-4`, one **NVIDIA L4**.

This is the codelab's toolchain - Colab Enterprise, cuDF, the `cudf.pandas` profilers,
GCS - applied to a real dataset instead of the sample one: **1.19 million Connecticut
real-estate transactions (2001-2024)** joined to **municipal mill rates** across 169
towns, then explained in plain English by **Gemma** with every generated number verified.

The claim being tested is the one the learning path makes: *no code changes required*.
So the pipeline lives in a single file with **zero GPU code in it**, and we run that one
file twice:

```
python               ct_pipeline.py      # CPU pandas
python -m cudf.pandas ct_pipeline.py     # NVIDIA L4
```

> **A note on benchmark method.** The codelab A/Bs by calling a function with two
> different pandas modules in one kernel, then restarting the kernel to get a clean CPU
> baseline. That works, but it is fragile: `%load_ext cudf.pandas` patches pandas
> process-wide, so a stale import can silently contaminate the "CPU" run. This notebook
> runs each engine in its **own subprocess** instead. Process isolation makes
> contamination impossible, and it is the documented non-notebook entry point
> (`python -m cudf.pandas`), so the thing being measured is unambiguous.

> **Cost.** `g2-standard-4` + L4 runs roughly **$0.70-0.90/hour**. The last section
> deletes the bucket and the local data. Delete the runtime too - it does not stop on
> its own until the idle timeout.
"""))

    c.append(md("## 0. Confirm the runtime"))
    c.append(code("""
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
print()
!free -g | head -2
!nproc --all | xargs echo "vCPUs:"

import pandas as pd, numpy as np, matplotlib
print("\\npandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)
try:
    import cudf; print("cudf", cudf.__version__, "(preinstalled in Colab Enterprise)")
except ImportError:
    print("cudf NOT found - check the runtime template has a GPU attached")
"""))

    c.append(md(DATA_INTRO))
    c.append(writefile_cell("prepare_data.py"))
    c.append(code("""
import subprocess, sys
# check=True: a schema mismatch at the portal must stop the run here, not
# silently hand a half-empty frame to the pipeline.
subprocess.run([sys.executable, "prepare_data.py", "--data-dir", "data"], check=True)
"""))

    c.append(md(PIPELINE_INTRO))
    c.append(writefile_cell("ct_pipeline.py"))
    c.append(writefile_cell("compare_artifacts.py"))

    c.append(md("""
## 3. Benchmark: the same file, two engines

Each run is its own process, so the CPU baseline is genuinely clean - no kernel restart
required, and no chance of a patched `pandas` leaking across the comparison.
"""))
    c.append(code("""
# subprocess, not `!python`. A `!` magic ignores the exit code, so a pipeline
# crash would scroll past and surface much later as a confusing
# FileNotFoundError on the results file. check=True stops here instead.
import subprocess, sys

def run_pipeline(*extra, engine="CPU"):
    cmd = [sys.executable]
    if engine == "GPU":
        cmd += ["-m", "cudf.pandas"]
    cmd += ["ct_pipeline.py", "--data-dir", "data", *extra]
    print(f"$ {' '.join(cmd)}\\n")
    subprocess.run(cmd, check=True)

run_pipeline("--out", "results_cpu.json", "--artifacts", "artifacts_cpu", engine="CPU")
"""))
    c.append(code("""
run_pipeline("--out", "results_gpu.json", "--artifacts", "artifacts", engine="GPU")
"""))

    c.append(md(CORRECTNESS_INTRO))
    c.append(code(CORRECTNESS_CODE))
    c.append(code(COMPARE_CODE))
    c.append(md("### Where the time went"))
    c.append(code(TIMINGS_CODE))
    c.append(md(STYLE_INTRO))
    c.append(code(STYLE_CODE))
    c.append(code(FIG1_CODE))

    c.append(md("""
## 4. Scaling study

A single dataset size tells you almost nothing - GPU work carries fixed overhead
(host-to-device transfer, kernel launch), so the interesting question is how the gap
*moves* as data grows. `--scale N` replicates the dataset N times with jittered serial
numbers, so dedupe and the high-cardinality groupby keep doing real work.

> **Watch host RAM.** `g2-standard-4` has only **16 GB of system memory**, and the CPU
> baseline holds the whole frame in it - the L4's 24 GB of VRAM is not the binding
> constraint here, the host is. Scales 1-4 (up to ~4.8M rows) are comfortable. If
> `scale 8` gets OOM-killed, that is the host running out, not the GPU: either drop it
> or move to `g2-standard-8`.
"""))
    c.append(code("""
import json, subprocess

SCALES = [1, 2, 4]      # add 8 if the runtime has the headroom
rows = []

for s in SCALES:
    for engine, cmd in [("CPU", ["python"]), ("GPU", ["python", "-m", "cudf.pandas"])]:
        out = f"scale_{engine.lower()}_{s}.json"
        subprocess.run(cmd + ["ct_pipeline.py", "--data-dir", "data",
                              "--scale", str(s), "--out", out], check=True)
        r = json.load(open(out))
        rows.append({"engine": engine, "scale": s, "rows": r["rows_in"],
                     "total_s": r["total_seconds"],
                     "vectorised_s": r["vectorised_seconds"]})
        print(f"  {engine} scale={s} ({r['rows_in']:,} rows): {r['vectorised_seconds']:.2f}s")

scaling = pd.DataFrame(rows)
# fill_readme.py reads this to build the scaling table.
scaling.to_json("scaling.json", orient="records", indent=2)
scaling
"""))
    c.append(code(FIG2_CODE))

    c.append(md("""
## 5. Profiling: proving where the fallback happens

The subprocess benchmark shows *that* some stages don't accelerate. The `cudf.pandas`
profilers show *why*, line by line.

This is the codelab's technique pointed at real code. Load the extension in-kernel
first - from here on this kernel is GPU-backed.
"""))
    c.append(code("""
%load_ext cudf.pandas
import pandas as pd
pd.DataFrame({"a": [1]})   # force the accelerator fully active
print(pd)
"""))

    c.append(md("""
### Line-level profile

Three real pipeline operations, then one deliberate anti-pattern. Watch the last line:
a row-wise `.apply()` with a Python lambda cannot be compiled to a GPU kernel, so the
profiler will attribute it to the CPU while everything above it runs on the L4.
"""))
    c.append(code("""
%%cudf.pandas.line_profile
df = pd.read_parquet("data/real_estate.parquet")
df["saleamount"] = pd.to_numeric(df["saleamount"], errors="coerce")
df["town"] = df["town"].str.strip().str.upper()
df["street"] = (df["address"].fillna("").str.strip().str.upper()
                  .str.replace(r"^[0-9\\-]+\\s+", "", regex=True)
                  .str.replace(r"\\s+(UNIT|APT|#)\\s*\\S*$", "", regex=True))
streets = df.groupby(["town", "street"])["saleamount"].agg(["size", "median"])
flags = df.head(50_000).apply(lambda r: 1 if r["saleamount"] > 0 else 0, axis=1)
"""))

    c.append(md("""
### Function-level profile

The same work, summarised per function rather than per line - useful for spotting a
fallback buried inside a call you did not write.
"""))
    c.append(code("""
%%cudf.pandas.profile
df2 = pd.read_parquet("data/real_estate.parquet")
df2["saleamount"] = pd.to_numeric(df2["saleamount"], errors="coerce")
summary = (df2[df2["saleamount"] > 5000]
             .groupby(["town", "listyear"])["saleamount"]
             .agg(["size", "median", "mean"]))
summary.head()
"""))

    c.append(md("""
## 6. Google Cloud Storage

The pipeline's outputs belong somewhere durable - the runtime's local disk dies with the
runtime. Colab Enterprise runtimes carry credentials to read and write GCS directly, and
`read_parquet` / `to_parquet` on a `gs://` path is GPU-accelerated the same as local IO.
"""))
    c.append(code("""
from google.cloud import storage
import uuid

unique_suffix = uuid.uuid4().hex[:12]
bucket_name = f"ct-property-pulse-{unique_suffix}"
client = storage.Client()
project_id = client.project

try:
    bucket = client.create_bucket(bucket_name)
    print(f"Created bucket: gs://{bucket.name}")
except Exception as e:
    print(f"Bucket creation failed (may already exist): {e}")
"""))
    c.append(code("""
%%cudf.pandas.line_profile
import glob, os

# Push the cleaned source data and every derived table to GCS.
for path in ["data/real_estate.parquet"] + sorted(glob.glob("artifacts/*.parquet")):
    name = os.path.basename(path)
    dest = f"gs://{bucket_name}/{name}"
    pd.read_parquet(path).to_parquet(dest, index=False)
    print(f"  wrote {dest}")
"""))
    c.append(code("""
%%cudf.pandas.line_profile
# Read one back to confirm the round trip.
town_year = pd.read_parquet(f"gs://{bucket_name}/town_year.parquet")
print(f"{len(town_year):,} rows read back from GCS")
town_year.head()
"""))
    c.append(code("""
from IPython.display import Markdown
gcs_url = f"https://console.cloud.google.com/storage/browser/{bucket_name}?project={project_id}"
Markdown(f"**[View the bucket in the Cloud Console]({gcs_url})**")
"""))

    c.append(md(GEMMA_INTRO))
    c.append(code(HF_LOGIN))
    c.append(code("!pip install -q -U transformers accelerate"))
    c.append(writefile_cell("gemma_briefs.py"))
    c.append(md("""
The L4 is an Ada-generation card, so it supports **bfloat16** natively - which is what
Gemma 3 was trained in. On a T4 (Turing) you would fall back to float16 and risk
overflow. One of the small, real advantages of the better GPU.
"""))
    c.append(code("""
# subprocess, not `!python` - see the pipeline cells. A `!` magic ignores the
# exit code, so a Gemma failure would scroll past and section 10 would upload a
# run with briefs.json quietly missing.
import subprocess, sys
subprocess.run([sys.executable, "gemma_briefs.py",
                "--artifacts", "artifacts", "--out", "briefs.json",
                "--towns", "12", "--dtype", "bfloat16"], check=True)
"""))
    c.append(code(BRIEFS_DISPLAY))

    c.append(md("## 8. What the data says"))
    c.append(code(FIG3_CODE))

    c.append(md(FINDINGS_ENTERPRISE))

    c.append(md("""
## 10. Save every output to GCS

**This cell is load-bearing for a headless run.** The runtime's local disk is destroyed
when the execution ends. `gcloud colab executions` saves the *executed notebook* to
your output bucket, but nothing else - so the benchmark JSON and the figures would be
gone, and `fill_readme.py` would have nothing to read.

Everything the run produced goes up here.
"""))
    c.append(code("""
import glob, os
from google.cloud import storage as _storage

_bucket = _storage.Client().bucket(bucket_name)

wanted = (["results_cpu.json", "results_gpu.json", "scaling.json", "briefs.json"]
          + sorted(glob.glob("fig*.png"))
          + sorted(glob.glob("scale_*.json")))

uploaded = 0
for path in wanted:
    if not os.path.exists(path):
        print(f"  skip (not found): {path}")
        continue
    _bucket.blob(f"outputs/{os.path.basename(path)}").upload_from_filename(path)
    print(f"  uploaded gs://{bucket_name}/outputs/{os.path.basename(path)}")
    uploaded += 1

print(f"\\n{uploaded} files saved. Retrieve them with:")
print(f"  gcloud storage cp -r gs://{bucket_name}/outputs ./gcp_results/")
print(f"  python fill_readme.py --results-dir gcp_results/outputs")
"""))

    c.append(md("""
## 11. Clean up

**Run this.** The bucket and the runtime both bill until you remove them.
"""))
    c.append(code("""
# Local scratch only. The runtime's disk is discarded anyway; this just frees
# space if you keep working in an interactive session.
#
# NOTE: the bucket is deliberately NOT deleted here. Section 10 just wrote every
# result into it, and this cell runs immediately afterwards - deleting the bucket
# now would destroy the outputs before you ever retrieved them. Tear the bucket
# down from the terminal, after you have the files:  ./gcp_teardown.sh --all
!rm -rf data artifacts artifacts_cpu
print("Local scratch cleared. Bucket left intact - your results are in it.")
"""))
    c.append(md("""
### Then stop paying for the runtime

**If this notebook ran via `gcloud colab executions`**, the runtime is already gone -
executions tear themselves down. Nothing to do. Confirm with:

```bash
gcloud colab runtimes list --region=us-central1
```

**If you ran it interactively**, the runtime keeps billing until its idle timeout:

```bash
gcloud colab runtimes list --region=us-central1
gcloud colab runtimes delete RUNTIME_ID --region=us-central1
```

Then pull your results down and build the README table:

```bash
gcloud storage cp -r gs://YOUR_BUCKET/outputs ./gcp_results/
python fill_readme.py --results-dir gcp_results/outputs
```
"""))
    return c


FINDINGS_COLAB = """
## 7. What I actually learned

**1. "No code changes required" is true, and that is the surprising part.**
The pipeline file has no CUDA, no device management, no `.to_gpu()`. `python -m cudf.pandas`
in front of the same script is the whole integration. For a data engineer with an existing
pandas codebase, that is a genuinely low-risk thing to try.

**2. The accelerator is only as good as the pandas you wrote.**
The single biggest win in this project was not the GPU. It was replacing
`agg(lambda s: s.quantile(0.25))` with `groupby.quantile(0.25)` - same numbers, but a
Python callback per group became one native kernel. That change alone cut the aggregation
stage by roughly 40x *on CPU*, before any GPU was involved. Idiomatic, vectorised pandas
is the prerequisite; the GPU multiplies it. Sloppy pandas gets you a silent CPU fallback
and no speedup at all.

**3. Know where the fallback boundary is.**
`row_apply` is in this pipeline on purpose, and it never accelerates - a Python lambda over
rows cannot be compiled to a kernel. `groupby().rolling()` sits near the boundary too. The
per-stage timing table is what makes this visible; a single end-to-end number would have
averaged the truth away.

**4. Small data does not need a GPU, and saying so matters.**
At the base 1.19M rows several stages are near parity - fixed overhead dominates. The gap
opens with volume. Recommending a GPU for a 50k-row job would be bad engineering advice.

**5. The right division of labour with an open model.**
Gemma never sees a row of data. It sees a dozen numbers cuDF computed and writes a
paragraph. Then a deterministic verifier checks that every number it wrote traces back to
one we gave it. Compute what must be exact; generate what must be readable; verify the
seam between them.

---

### Reuse this

Every state runs a Socrata portal. To point this at yours, change two URLs in
`prepare_data.py` and the column map beside them. The pipeline, the benchmark harness,
the grounding verifier, and the charts are portal-agnostic.

**Built for the Google Cloud x NVIDIA Golden Ticket contest, learning path:
*Speed Up Data Analytics on GPUs*.**
"""

FINDINGS_ENTERPRISE = """
## 9. What I actually learned

**1. "No code changes required" is true, and that is the surprising part.**
The pipeline file has no CUDA, no device management, no `.to_gpu()`. `python -m cudf.pandas`
in front of the same script is the whole integration. For a data engineer with an existing
pandas codebase, that is a genuinely low-risk thing to try.

**2. The accelerator is only as good as the pandas you wrote.**
The single biggest win in this project was not the GPU. It was replacing
`agg(lambda s: s.quantile(0.25))` with `groupby.quantile(0.25)` - same numbers, but a
Python callback per group became one native kernel. That change alone cut the aggregation
stage by roughly 40x *on CPU*, before any GPU was involved. Idiomatic, vectorised pandas
is the prerequisite; the GPU multiplies it.

**3. The profiler is how you find the boundary, and the boundary is the whole skill.**
The line profiler attributes the row-wise `.apply()` to the CPU while every vectorised
line above it runs on the L4. That single output is more useful than any speedup number,
because it tells you *which code to rewrite*. Measuring told me a stage was slow;
profiling told me why.

**4. Benchmark by process, not by kernel state.**
`%load_ext cudf.pandas` patches pandas process-wide. Comparing engines inside one kernel
means trusting that no stale import survived the restart. Two subprocesses cannot
contaminate each other, and the fingerprint check proves both produced identical output
before any timing is read.

**5. Small data does not need a GPU, and saying so matters.**
At the base 1.19M rows several stages are near parity - fixed overhead dominates. The gap
opens with volume. On `g2-standard-4` the binding constraint at scale is the host's 16 GB
of RAM, not the L4's 24 GB of VRAM: the CPU baseline runs out of memory before the GPU
run does. Recommending a GPU for a 50k-row job would be bad engineering advice.

**6. The right division of labour with an open model.**
Gemma never sees a row of data. It sees a dozen numbers cuDF computed and writes a
paragraph. Then a deterministic verifier checks that every number it wrote traces back to
one we gave it. Compute what must be exact; generate what must be readable; verify the
seam between them.

---

### Reuse this

Every state runs a Socrata portal. To point this at yours, change two URLs in
`prepare_data.py` and the column map beside them. The pipeline, the benchmark harness,
the grounding verifier, and the charts are portal-agnostic.

**Built for the Google Cloud x NVIDIA Golden Ticket contest, learning path:
*Speed Up Data Analytics on GPUs*.**
"""


META = {
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}


def write(cells, path, meta):
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}
    (HERE / path).write_text(json.dumps(nb, indent=1))
    print(f"wrote {path}  ({len(cells)} cells)")


if __name__ == "__main__":
    targets = sys.argv[1:] or ["colab", "enterprise"]
    if "colab" in targets:
        write(build_colab(), "CT_Property_Pulse.ipynb", META)
    if "enterprise" in targets:
        meta = json.loads(json.dumps(META))
        meta["colab"]["gpuType"] = "L4"
        write(build_enterprise(), "CT_Property_Pulse_Enterprise.ipynb", meta)
