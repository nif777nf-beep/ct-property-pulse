#!/usr/bin/env python
"""
CT Property Pulse - a civic-data pipeline that runs unchanged on CPU or GPU.

The entire point of this file is that it contains ZERO GPU code. It is ordinary
pandas. The same file is executed twice:

    python              ct_pipeline.py --out results_cpu.json     # CPU pandas
    python -m cudf.pandas ct_pipeline.py --out results_gpu.json   # NVIDIA cuDF

The second command swaps a GPU-backed implementation in underneath pandas via
the cudf.pandas accelerator. Nothing below changes. Each stage is timed
separately so we can see where the GPU actually wins, and where the accelerator
falls back to CPU (which it does, silently and correctly, for unsupported ops).

Usage:
    python ct_pipeline.py --data-dir data --out results_cpu.json --scale 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Instrumentation
# --------------------------------------------------------------------------

TIMINGS: "list[dict]" = []


@contextmanager
def stage(name: str, note: str = ""):
    """Time one pipeline stage and record it."""
    t0 = time.perf_counter()
    yield
    elapsed = time.perf_counter() - t0
    TIMINGS.append({"stage": name, "seconds": round(elapsed, 4), "note": note})
    print(f"  {name:<28} {elapsed:8.3f}s  {note}", flush=True)


def accelerator_active() -> bool:
    """True when this process is running under `python -m cudf.pandas`."""
    try:
        import cudf.pandas  # noqa: F401

        if getattr(cudf.pandas, "LOADED", False):
            return True
    except Exception:
        pass
    # Fallback sniff: under the accelerator, pandas types are proxy types.
    return "cudf" in type(pd.DataFrame()).__module__.lower()


def gpu_name() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        name = out.stdout.strip().splitlines()
        return name[0] if name else "unknown"
    except Exception:
        return "unavailable"


# --------------------------------------------------------------------------
# Pipeline stages - plain pandas, start to finish
# --------------------------------------------------------------------------

# Non-arms-length transfers. These are foreclosures, family transfers, tax
# sales and so on: they are legally sales but they are not market prices, so
# every stage downstream of the filter would be wrong without it.
NON_MARKET_PREFIXES = ("14", "25", "07", "08")


def load(data_dir: str, scale: int):
    """Read the prepared parquet files. `scale` replicates rows for a scaling study."""
    sales = pd.read_parquet(os.path.join(data_dir, "real_estate.parquet"))
    mills = pd.read_parquet(os.path.join(data_dir, "mill_rates.parquet"))

    if scale > 1:
        # Replicate to study how the CPU/GPU gap moves with data volume.
        # Serial numbers are jittered so dedupe still has real work to do.
        parts = []
        for i in range(scale):
            part = sales.copy()
            part["serialnumber"] = part["serialnumber"] + (i * 1_000_000)
            parts.append(part)
        sales = pd.concat(parts, ignore_index=True)

    return sales, mills


def clean_types(sales: pd.DataFrame) -> pd.DataFrame:
    """Coerce to real dtypes and drop rows that cannot support any analysis."""
    sales["saleamount"] = pd.to_numeric(sales["saleamount"], errors="coerce")
    sales["assessedvalue"] = pd.to_numeric(sales["assessedvalue"], errors="coerce")
    sales["listyear"] = pd.to_numeric(sales["listyear"], errors="coerce")
    sales["daterecorded"] = pd.to_datetime(sales["daterecorded"], errors="coerce")

    sales = sales[
        sales["saleamount"].notna()
        & sales["assessedvalue"].notna()
        & sales["daterecorded"].notna()
        & (sales["saleamount"] > 5_000)          # $1 deeds, clerical placeholders
        & (sales["saleamount"] < 50_000_000)     # portfolio transfers, not homes
        & (sales["assessedvalue"] > 0)
    ]
    return sales.reset_index(drop=True)


def string_normalize(sales: pd.DataFrame) -> pd.DataFrame:
    """Vectorised string work. This is where GPU string kernels earn their keep."""
    sales["town"] = sales["town"].str.strip().str.upper()
    sales["address"] = sales["address"].fillna("").str.strip().str.upper()
    sales["propertytype"] = (
        sales["propertytype"].fillna("UNKNOWN").str.strip().str.title()
    )

    # Collapse the address to a street name so transactions on the same street
    # can be grouped: drop the leading house number and the trailing unit.
    sales["street"] = (
        sales["address"]
        .str.replace(r"^[0-9\-]+\s+", "", regex=True)
        .str.replace(r"\s+(UNIT|APT|#)\s*\S*$", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    sales["street_suffix"] = sales["street"].str.extract(r"\b([A-Z]{2,4})$", expand=False)

    # The non-use code marks non-arms-length transfers.
    sales["nonusecode"] = sales["nonusecode"].fillna("").str.strip()
    sales["is_market_sale"] = ~sales["nonusecode"].str.startswith(NON_MARKET_PREFIXES)

    return sales


def feature_engineer(sales: pd.DataFrame) -> pd.DataFrame:
    """Derive the analytic columns."""
    sales["year"] = sales["daterecorded"].dt.year
    sales["month"] = sales["daterecorded"].dt.month
    # Month ordinal, zero-based so year = ym // 12 and month = ym % 12 + 1.
    sales["ym"] = sales["year"] * 12 + (sales["month"] - 1)

    # The assessment ratio is the state's own valuation divided by what the
    # property actually sold for. Well above 0.70 means the town is assessing
    # high relative to the market; well below means the market has run ahead
    # of the last revaluation.
    sales["assess_ratio"] = sales["assessedvalue"] / sales["saleamount"]
    sales["log_price"] = np.log10(sales["saleamount"])

    sales["price_band"] = pd.cut(
        sales["saleamount"],
        bins=[0, 150_000, 300_000, 500_000, 800_000, 1_500_000, np.inf],
        labels=["<150k", "150-300k", "300-500k", "500-800k", "800k-1.5M", "1.5M+"],
    )

    # Assessment ratios outside this band are almost always data entry errors
    # or non-market transfers that slipped past the non-use code.
    sales["ratio_outlier"] = (sales["assess_ratio"] < 0.10) | (sales["assess_ratio"] > 2.00)
    return sales


def dedupe(sales: pd.DataFrame) -> pd.DataFrame:
    """The same deed occasionally appears twice across list years."""
    return sales.drop_duplicates(subset=["serialnumber", "town", "listyear"]).reset_index(
        drop=True
    )


def aggregate_town_year(sales: pd.DataFrame) -> pd.DataFrame:
    """The core multi-key aggregation.

    The quantiles are deliberately NOT expressed as `agg(lambda s: s.quantile(...))`.
    A Python lambda inside agg forces a per-group callback that neither pandas nor
    the GPU can vectorise; `groupby.quantile()` is a single native kernel on both.
    Same numbers, and it is the difference between a stage that accelerates and a
    stage that does not.
    """
    clean = sales[sales["is_market_sale"] & ~sales["ratio_outlier"]]
    g = clean.groupby(["town", "year", "propertytype"])
    agg = g.agg(
        sales=("saleamount", "size"),
        median_price=("saleamount", "median"),
        mean_price=("saleamount", "mean"),
        median_assess_ratio=("assess_ratio", "median"),
    )
    agg["p25_price"] = g["saleamount"].quantile(0.25)
    agg["p75_price"] = g["saleamount"].quantile(0.75)
    return agg.reset_index()


def aggregate_street_level(sales: pd.DataFrame) -> pd.DataFrame:
    """High-cardinality groupby: every street in every town.

    Hundreds of thousands of groups on the real dataset. This is the stage that
    separates the two engines most clearly - group-by cardinality is exactly
    where a GPU hash aggregation pulls away from a CPU one.
    """
    clean = sales[sales["is_market_sale"] & ~sales["ratio_outlier"]]
    st = (
        clean.groupby(["town", "street"])
        .agg(
            sales=("saleamount", "size"),
            median_price=("saleamount", "median"),
            first_year=("year", "min"),
            last_year=("year", "max"),
        )
        .reset_index()
    )
    st["years_active"] = st["last_year"] - st["first_year"] + 1
    return st[st["sales"] >= 3].reset_index(drop=True)


def rolling_trend(sales: pd.DataFrame) -> pd.DataFrame:
    """12-month rolling median price per town.

    Note for the writeup: `groupby().rolling()` is the stage most likely to fall
    back to CPU under the accelerator. It is isolated here on purpose so the
    fallback shows up as its own line in the timing table instead of hiding
    inside a larger stage.
    """
    clean = sales[sales["is_market_sale"] & ~sales["ratio_outlier"]]
    monthly = (
        clean.groupby(["town", "ym"], as_index=False)["saleamount"]
        .median()
        .sort_values(["town", "ym"])
        .reset_index(drop=True)
    )
    rolled = (
        monthly.groupby("town")["saleamount"]
        .rolling(window=12, min_periods=3)
        .mean()
        .reset_index(drop=True)
    )
    monthly["rolling_12mo_median"] = np.asarray(rolled)
    return monthly


def join_mill_rates(agg: pd.DataFrame, mills: pd.DataFrame) -> pd.DataFrame:
    """Attach each town's tax rate and estimate the annual bill on a median home.

    A mill is $1 of tax per $1,000 of assessed value. Connecticut assesses at
    70% of market value, so the bill on a median-priced home is
    median_price * 0.70 * mill_rate / 1000.
    """
    m = mills.copy()
    m["municipality"] = m["municipality"].str.strip().str.upper()
    m["mill_rate_real_personal"] = pd.to_numeric(
        m["mill_rate_real_personal"], errors="coerce"
    )
    m["grand_list_year"] = pd.to_numeric(m["grand_list_year"], errors="coerce")

    # Drop special taxing districts (fire districts, lake associations). They
    # carry their own rate on top of the town rate and would double-count.
    m = m[
        ~m["municipality"].str.contains(" - ", regex=False)
        & m["mill_rate_real_personal"].notna()
        & m["grand_list_year"].notna()
    ]
    m = m.drop_duplicates(subset=["municipality", "grand_list_year"])
    m = m[["municipality", "grand_list_year", "mill_rate_real_personal"]]

    out = agg.merge(
        m,
        left_on=["town", "year"],
        right_on=["municipality", "grand_list_year"],
        how="inner",
    )
    out["est_annual_tax"] = out["median_price"] * 0.70 * out["mill_rate_real_personal"] / 1000
    out["tax_as_pct_of_price"] = out["est_annual_tax"] / out["median_price"] * 100
    return out.drop(columns=["municipality", "grand_list_year"])


def town_similarity(agg: pd.DataFrame) -> pd.DataFrame:
    """Which towns' housing markets move together?

    Pivot to a town x year matrix of median single-family price, then correlate
    every town against every other. This is the densest numeric stage in the
    pipeline.
    """
    sf = agg[agg["propertytype"].isin(["Single Family", "Residential"])]
    mat = sf.pivot_table(index="year", columns="town", values="median_price", aggfunc="median")
    mat = mat.dropna(axis=1, thresh=8)  # towns with at least 8 years of history
    return mat.corr()


def rank_towns(joined: pd.DataFrame, latest_year: int) -> pd.DataFrame:
    """Leaderboard for the most recent complete year."""
    cur = joined[(joined["year"] == latest_year) & (joined["sales"] >= 15)]
    cur = cur.groupby("town").agg(
        sales=("sales", "sum"),
        median_price=("median_price", "median"),
        mill_rate=("mill_rate_real_personal", "median"),
        est_annual_tax=("est_annual_tax", "median"),
        tax_as_pct_of_price=("tax_as_pct_of_price", "median"),
    )
    return cur.sort_values("median_price", ascending=False).reset_index()


def row_apply_known_fallback(sales: pd.DataFrame) -> int:
    """A deliberate anti-pattern, kept for the writeup.

    `.apply()` with a Python lambda over rows cannot be compiled to a GPU
    kernel, so the accelerator falls back to CPU here. Including it makes the
    boundary visible: vectorised pandas accelerates, row-wise Python does not.
    Capped at 50k rows so it illustrates the boundary without dominating the run.
    """
    sample = sales.head(50_000)
    flags = sample.apply(
        lambda r: 1 if (r["saleamount"] > 0 and r["assess_ratio"] > 0.7) else 0, axis=1
    )
    return int(flags.sum())


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def fingerprint(df: pd.DataFrame, cols: "list[str]") -> str:
    """Hash of a result table's STRUCTURE - keys and exact integer columns only.

    Deliberately excludes float columns. An earlier version hashed rounded
    floats, and that was a mistake: a GPU reduction sums in a different order,
    floating-point addition is not associative, and a last-bit difference of
    ~1e-16 relative can land either side of a round(x, 2) boundary and change
    the string entirely. The hash then screams "different results" about
    numbers that agree to every digit a human would print.

    So the hash answers "are these the same rows, with the same counts?" -
    a question with a genuinely exact answer. Whether the floats agree is a
    question about tolerance, and compare_artifacts.py answers that one
    properly, with a measured deviation instead of a boolean.
    """
    usable = [c for c in cols if c in df.columns and df[c].dtype.kind != "f"]
    d = df[usable].copy()
    d = d.sort_values(usable).reset_index(drop=True)
    payload = d.to_csv(index=False)
    if not isinstance(payload, str):
        payload = str(payload)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--scale", type=int, default=1, help="replicate the dataset N times")
    ap.add_argument("--artifacts", default="", help="optional dir to write result tables")
    args = ap.parse_args()

    engine = "cudf.pandas (GPU)" if accelerator_active() else "pandas (CPU)"
    print(f"\nEngine: {engine}   scale={args.scale}x", flush=True)
    print("-" * 62, flush=True)

    t_total = time.perf_counter()

    with stage("01_load"):
        sales, mills = load(args.data_dir, args.scale)
    n_raw = len(sales)

    with stage("02_clean_types"):
        sales = clean_types(sales)

    with stage("03_string_normalize"):
        sales = string_normalize(sales)

    with stage("04_feature_engineer"):
        sales = feature_engineer(sales)

    with stage("05_dedupe"):
        sales = dedupe(sales)

    with stage("06_aggregate_town_year"):
        agg = aggregate_town_year(sales)

    with stage("07_aggregate_street_level", "high-cardinality groupby"):
        streets = aggregate_street_level(sales)

    with stage("08_rolling_trend", "groupby.rolling - may fall back"):
        monthly = rolling_trend(sales)

    with stage("09_join_mill_rates"):
        joined = join_mill_rates(agg, mills)

    with stage("10_town_similarity"):
        corr = town_similarity(agg)

    latest = int(joined["year"].max()) if len(joined) else 0
    with stage("11_rank_towns"):
        ranks = rank_towns(joined, latest)

    with stage("12_row_apply", "known CPU fallback - by design"):
        n_flagged = row_apply_known_fallback(sales)

    total = time.perf_counter() - t_total

    # The row-wise apply cannot run on the GPU by construction. Reporting the
    # total both ways keeps the headline number honest.
    vectorised = round(sum(t["seconds"] for t in TIMINGS if t["stage"] != "12_row_apply"), 4)

    result = {
        "engine": engine,
        "accelerated": accelerator_active(),
        "gpu": gpu_name(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scale": args.scale,
        "rows_in": int(n_raw),
        "rows_after_clean": int(len(sales)),
        "agg_rows": int(len(agg)),
        "street_groups": int(len(streets)),
        "joined_rows": int(len(joined)),
        "corr_towns": int(corr.shape[0]),
        "latest_year": latest,
        "n_flagged": int(n_flagged),
        "total_seconds": round(total, 4),
        "vectorised_seconds": vectorised,
        "timings": TIMINGS,
        "fingerprint_agg": fingerprint(agg, ["town", "year", "propertytype", "sales"]),
        "fingerprint_ranks": fingerprint(ranks, ["town", "sales"]),
    }

    print("-" * 62)
    print(f"  {'TOTAL':<28} {total:8.3f}s")
    print(f"  {'TOTAL (vectorised only)':<28} {vectorised:8.3f}s")
    print(f"  result fingerprint (agg): {result['fingerprint_agg']}")

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    if args.artifacts:
        os.makedirs(args.artifacts, exist_ok=True)
        # to_pandas() materialises off-GPU when the accelerator is active.
        for name, df in [
            # agg is saved so a CPU/GPU disagreement is diagnosable. It is the
            # widest table (every town x year x property type, including years
            # the mill-rate join later drops), so a difference that shows up
            # nowhere else shows up here.
            ("agg.parquet", agg),
            ("town_year.parquet", joined),
            ("monthly.parquet", monthly),
            ("ranks.parquet", ranks),
            ("streets.parquet", streets),
        ]:
            out = df
            if hasattr(out, "to_pandas"):
                out = out.to_pandas()
            out.to_parquet(os.path.join(args.artifacts, name), index=False)
        corr_out = corr
        if hasattr(corr_out, "to_pandas"):
            corr_out = corr_out.to_pandas()
        corr_out.to_parquet(os.path.join(args.artifacts, "town_corr.parquet"))

    print(f"  wrote {args.out}\n")


if __name__ == "__main__":
    main()
