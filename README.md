# CT Property Pulse

**A civic-data pipeline that runs unchanged on CPU or GPU.**

1.19 million Connecticut real-estate transactions (2001–2024), joined to municipal
mill rates, aggregated on an NVIDIA GPU via cuDF, and explained in plain English by
Gemma — with every generated number verified against the computed figures.

Built for the Google Cloud × NVIDIA Golden Ticket contest.
Learning path: **Speed Up Data Analytics on GPUs**.

<!-- Add after your first run:
| ![stage speedup](fig1_stage_speedup.png) | ![scaling](fig2_scaling.png) |
|---|---|
-->

---

## The problem

Connecticut publishes two datasets that belong together and never are:

| Dataset | ID | Rows |
|---|---|---|
| [Real Estate Sales 2001–2024](https://data.ct.gov/Housing-and-Development/Real-Estate-Sales-2001-2024-GL/5mzw-sjtu) | `5mzw-sjtu` | ~1,189,000 |
| [Mill Rates FY2014–2026](https://data.ct.gov/Local-Government/Mill-Rates-for-FY-2014-2026/emyx-j53e) | `emyx-j53e` | ~5,100 |

The sales file says what properties sold for. The mill-rate file says what each town
taxes per $1,000 of assessed value. Neither answers the question a resident actually
has — *what does the median home in my town cost to own?* — because answering it means
cleaning a million-row file, filtering out the transfers that aren't market sales,
aggregating by town, year and property type, and joining across 169 municipalities and
24 years.

That is a real data-engineering workload on a dataset small enough to fit on a free
Colab T4. Which makes it a good place to test the claim the learning path makes.

## The claim being tested

> *Accelerate analytics for large data sets on Google Cloud by tapping into NVIDIA
> GPUs — **no code changes required**.*

So `ct_pipeline.py` contains **zero GPU code**. No CUDA, no device management, no
`.to_gpu()`. It is ordinary pandas. The same file is executed twice:

```bash
python                ct_pipeline.py --out results_cpu.json    # CPU pandas
python -m cudf.pandas ct_pipeline.py --out results_gpu.json    # NVIDIA cuDF
```

Everything else in this repo is measurement.

## Architecture

```
data.ct.gov ──> prepare_data.py ──> parquet
                                      │
                                      ▼
                            ct_pipeline.py  (12 timed stages)
                            ├── same source file
                            ├── run 1: CPU pandas
                            └── run 2: python -m cudf.pandas
                                      │
                     ┌────────────────┼────────────────┐
                     ▼                ▼                ▼
              fingerprint      per-stage timings   aggregate tables
              (must match)     (the benchmark)           │
                                                         ▼
                                              gemma_briefs.py
                                              ├── fact sheet from computed figures
                                              ├── Gemma writes the prose
                                              └── verify_brief() rejects any
                                                  number not in the fact sheet
```

## Results

<!-- RESULTS:START -->

**Hardware:** NVIDIA L4 &nbsp;|&nbsp; **Rows in:** 1,188,997 &nbsp;|&nbsp; **After cleaning:** 1,174,232 &nbsp;|&nbsp; **Street groups:** 62,694

Result fingerprints matched across engines (`0daa0d9103cc9198`), so both produced identical aggregates.

| Stage | CPU (s) | GPU (s) | Speedup |
|---|---:|---:|---:|
| `string normalize` | 6.33 | 0.15 | **41.90×** |
| `dedupe` | 0.88 | 0.06 | **14.33×** |
| `aggregate street level` <br><sub>high-cardinality groupby</sub> | 0.63 | 0.11 | **5.66×** |
| `aggregate town year` | 0.50 | 0.24 | **2.06×** |
| `rolling trend` <br><sub>groupby.rolling - may fall back</sub> | 0.29 | 0.15 | **2.01×** |
| `load` | 0.75 | 0.42 | **1.77×** |
| `clean types` | 0.45 | 0.33 | **1.37×** |
| `feature engineer` | 0.23 | 0.48 | **0.48×** ⚠️ |
| `join mill rates` | 0.02 | 0.07 | **0.23×** ⚠️ |
| `row apply` <br><sub>known CPU fallback - by design</sub> | 0.35 | 2.20 | **0.16×** ⚠️ |
| `rank towns` | 0.01 | 0.05 | **0.13×** ⚠️ |
| `town similarity` | 0.02 | 0.64 | **0.03×** ⚠️ |
| **Total** | **10.46** | **4.91** | **2.13×** |
| **Total (vectorised only)** | **10.10** | **2.69** | **3.75×** |

⚠️ marks stages that ran *slower* on the GPU. `row_apply` is a row-wise Python lambda and cannot be compiled to a kernel - it is in the pipeline deliberately, to show where the boundary is.

<!-- RESULTS:END -->

The correctness check — both engines fingerprinting to identical aggregates — runs
before any timing is reported, in the notebook and in `fill_readme.py` alike.

## What I learned

**"No code changes required" is true, and that is the surprising part.**
`python -m cudf.pandas` in front of an existing script is the whole integration. For
anyone with a pandas codebase already in production, that is a low-risk thing to try
on a Friday afternoon.

**The accelerator is only as good as the pandas you wrote.**
The single biggest win in this project was not the GPU. It was replacing
`agg(lambda s: s.quantile(0.25))` with `groupby.quantile(0.25)` — identical output,
but a Python callback per group became one native kernel, and the aggregation stage
dropped ~40× *on CPU alone*. Idiomatic vectorised pandas is the prerequisite; the GPU
multiplies it. Write a Python lambda and you get a silent CPU fallback and no speedup
at all.

**Know where the fallback boundary is.**
`12_row_apply` is in the pipeline deliberately and never accelerates — a row-wise
Python lambda cannot be compiled to a kernel. `groupby().rolling()` sits near the
boundary too. Timing every stage separately is what makes this visible; one
end-to-end number would have averaged the truth away.

**Small data does not need a GPU.**
At the base 1.19M rows several stages sit near parity, because fixed overhead
(host-to-device transfer, kernel launch) dominates. The gap opens with volume.
Recommending a GPU for a 50k-row job would be bad engineering advice, and the
scaling chart is there to show where the crossover actually is.

**The right division of labour with an open model.**
Gemma never sees a row of data. It sees a dozen figures cuDF computed and writes a
paragraph. Then `verify_brief()` extracts every number from the generated text and
asserts it appears in the fact sheet. A brief with an invented figure is rejected, not
published — which is the minimum bar for civic data, where a hallucinated tax number
is worse than no output at all.

## Running it

**Colab (recommended).** Open `CT_Property_Pulse.ipynb`, set **Runtime → Change runtime
type → T4 GPU**, and run all. The notebook is self-contained — it writes out every
module it needs.

**Locally**, with a CUDA GPU:

```bash
pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12
pip install -U transformers accelerate pandas pyarrow matplotlib

python prepare_data.py --data-dir data
python                ct_pipeline.py --data-dir data --out results_cpu.json
python -m cudf.pandas ct_pipeline.py --data-dir data --out results_gpu.json --artifacts artifacts
python gemma_briefs.py --artifacts artifacts --out briefs.json
```

**On Google Cloud, from the terminal.** No console clicking. This uses Colab Enterprise
*notebook executions*: an L4 is provisioned, the notebook runs to completion, results are
written to GCS, and the runtime tears itself down — so there is no idle clock to forget
about.

```bash
gcloud auth login && gcloud config set project YOUR_PROJECT
./gcp_run.sh --dry-run      # inspect the plan
./gcp_run.sh                # provision, run, retrieve
python fill_readme.py --results-dir gcp_results/<timestamp>
./gcp_teardown.sh           # remove template + secret
```

Requires `GPUS_ALL_REGIONS` and `NVIDIA_L4_GPUS` quota of at least 1 — both default to 0
on a new project, even a paid one, and must be requested explicitly.

**Offline / CI.** `make_fixture.py` generates a synthetic dataset with the identical
schema, so the pipeline runs with no network and no portal dependency:

```bash
python make_fixture.py --data-dir data_fixture --rows 200000
python ct_pipeline.py --data-dir data_fixture --out results_fixture.json
```

Gemma is a gated model — accept the licence once at
[huggingface.co/google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) and
supply a read token.

## Files

| File | What it is |
|---|---|
| `CT_Property_Pulse.ipynb` | The notebook. Self-contained; run this. |
| `CT_Property_Pulse_Enterprise.ipynb` | Colab Enterprise variant: adds the `cudf.pandas` profilers, a GCS round-trip, and cleanup. |
| `gcp_run.sh` | Provision an L4, run the notebook headlessly, retrieve results. All from the terminal. |
| `gcp_teardown.sh` | Remove everything `gcp_run.sh` created. |
| `fill_readme.py` | Writes the results table above from real benchmark JSON. |
| `ct_pipeline.py` | The pipeline. Zero GPU code, 12 timed stages. |
| `prepare_data.py` | Downloads the two CT datasets, caches as parquet. |
| `gemma_briefs.py` | Fact sheets → Gemma → numeric grounding verification. |
| `make_fixture.py` | Synthetic dataset with the real schema, for offline runs. |
| `build_notebook.py` | Assembles the notebook from the modules so they can't drift. |

## Reuse this for your state

Every US state runs a Socrata portal with the same API shape. To point this pipeline
at yours, change two URLs and the column map at the top of `prepare_data.py`:

```python
SALES_URL = "https://data.<your-state>.gov/api/views/<4x4>/rows.csv?accessType=DOWNLOAD"
```

The benchmark harness, the fingerprint correctness check, the grounding verifier and
the charts are all portal-agnostic.

## Licence

MIT for the code. The underlying datasets are published by the State of Connecticut
under its open-data terms.
