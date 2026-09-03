#!/usr/bin/env python
"""
Download the two Connecticut open-data sets and cache them as parquet.

Kept separate from the pipeline on purpose: network time is not compute time,
and letting it sit inside the benchmark would make the numbers meaningless.

    python prepare_data.py --data-dir data
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

# Connecticut Open Data Portal (Socrata). The 4x4 in each URL is the dataset id;
# swap it to point this pipeline at any other portal.
#
# Two different Socrata endpoints, on purpose:
#
#   /api/views/<id>/rows.csv  exports the human-facing DISPLAY names, which drift
#                             ("Municipality/District", "Mill Rate - Real &
#                             Personal Property"). Fine for the big file, where
#                             the display names happen to be stable and the
#                             export handles a million rows in one request.
#   /resource/<id>.csv        returns the stable API FIELD names
#                             (municipality, mill_rate_real_personal). No
#                             mapping needed, nothing to drift. Capped by
#                             $limit, so only for the small file.
#
# The first version of this script guessed the display names for the mill rates
# and got two of them wrong. The columns were dropped silently and the failure
# surfaced 200 lines later as a KeyError. Hence the API endpoint below, and the
# hard schema check at the bottom of each download.
SALES_URL = "https://data.ct.gov/api/views/5mzw-sjtu/rows.csv?accessType=DOWNLOAD"
MILLS_URL = "https://data.ct.gov/resource/emyx-j53e.csv?$limit=50000"

SALES_COLS = {
    "Serial Number": "serialnumber",
    "List Year": "listyear",
    "Date Recorded": "daterecorded",
    "Town": "town",
    "Address": "address",
    "Assessed Value": "assessedvalue",
    "Sale Amount": "saleamount",
    "Sales Ratio": "salesratio",
    "Property Type": "propertytype",
    "Non Use Code": "nonusecode",
    "Remarks": "remarks",
}

# The /resource/ endpoint already delivers these names, so there is nothing to map.
MILLS_COLS = {
    "grand_list_year": "grand_list_year",
    "fiscal_year": "fiscal_year",
    "town_code": "town_code",
    "service_district_code": "service_district_code",
    "municipality": "municipality",
    "mill_rate_real_personal": "mill_rate_real_personal",
    "mill_rate_motor_vehicle": "mill_rate_motor_vehicle",
    "flat_rate_fee_other_rate": "flat_rate_fee_other_rate",
}

# Columns the pipeline cannot run without. Checked immediately after download so
# a portal schema change fails here, loudly, instead of 200 lines downstream.
SALES_REQUIRED = ["serialnumber", "listyear", "daterecorded", "town", "address",
                  "assessedvalue", "saleamount", "propertytype", "nonusecode"]
MILLS_REQUIRED = ["grand_list_year", "municipality", "mill_rate_real_personal"]


def _rename(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Socrata column labels drift; match case-insensitively and keep the rest."""
    lookup = {k.lower().strip(): v for k, v in mapping.items()}
    return df.rename(columns={c: lookup.get(c.lower().strip(), c) for c in df.columns})


def require_columns(df: pd.DataFrame, required: "list[str]", what: str) -> None:
    """Fail now, with the real column list, rather than later with a KeyError."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(
            f"\n{what}: the download is missing {len(missing)} required column(s).\n"
            f"  missing : {missing}\n"
            f"  received: {list(df.columns)}\n\n"
            "The portal's column names have probably changed. Update the mapping\n"
            "at the top of prepare_data.py to match the 'received' list above."
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    print("Downloading real estate sales (~1.19M rows, this takes a minute)...")
    sales = pd.read_csv(SALES_URL, low_memory=False)
    sales = _rename(sales, SALES_COLS)
    require_columns(sales, SALES_REQUIRED, "Real estate sales")
    keep = [c for c in SALES_COLS.values() if c in sales.columns]
    sales = sales[keep]
    sales_path = os.path.join(args.data_dir, "real_estate.parquet")
    sales.to_parquet(sales_path, index=False)
    print(f"  {len(sales):,} rows, {len(keep)} columns -> {sales_path}")
    print(f"  columns: {keep}")

    print("\nDownloading municipal mill rates...")
    mills = pd.read_csv(MILLS_URL, low_memory=False)
    mills = _rename(mills, MILLS_COLS)
    require_columns(mills, MILLS_REQUIRED, "Mill rates")
    keep = [c for c in MILLS_COLS.values() if c in mills.columns]
    mills = mills[keep]
    mills_path = os.path.join(args.data_dir, "mill_rates.parquet")
    mills.to_parquet(mills_path, index=False)
    print(f"  {len(mills):,} rows, {len(keep)} columns -> {mills_path}")
    print(f"  columns: {keep}")

    # The join is the whole point of the second dataset; prove it will work.
    towns = set(sales["town"].dropna().str.strip().str.upper())
    munis = set(mills["municipality"].dropna().str.strip().str.upper())
    overlap = towns & munis
    print(f"\n  town/municipality join keys overlapping: {len(overlap)} "
          f"({len(towns)} towns, {len(munis)} municipality rows)")
    if len(overlap) < 100:
        raise SystemExit(
            f"  Only {len(overlap)} join keys match - expected ~169 Connecticut towns.\n"
            "  The join would silently produce almost no rows. Stopping here."
        )

    print("\nReady. Next:  python ct_pipeline.py --out results_cpu.json")


if __name__ == "__main__":
    main()
