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

# Connecticut Open Data Portal (Socrata). The 4x4 at the end of each URL is the
# dataset identifier; swap it to point this pipeline at any other portal.
SALES_URL = "https://data.ct.gov/api/views/5mzw-sjtu/rows.csv?accessType=DOWNLOAD"
MILLS_URL = "https://data.ct.gov/api/views/emyx-j53e/rows.csv?accessType=DOWNLOAD"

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

MILLS_COLS = {
    "Grand List Year": "grand_list_year",
    "Fiscal Year": "fiscal_year",
    "Town Code": "town_code",
    "Service District Code": "service_district_code",
    "Municipality": "municipality",
    "Mill Rate Real & Personal Property": "mill_rate_real_personal",
    "Mill Rate Motor Vehicle": "mill_rate_motor_vehicle",
    "Flat Rate Fee / Other Rate": "flat_rate_fee_other_rate",
}


def _rename(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Socrata column labels drift; match case-insensitively and keep the rest."""
    lookup = {k.lower().strip(): v for k, v in mapping.items()}
    return df.rename(columns={c: lookup.get(c.lower().strip(), c) for c in df.columns})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    print("Downloading real estate sales (~1.19M rows, this takes a minute)...")
    sales = pd.read_csv(SALES_URL, low_memory=False)
    sales = _rename(sales, SALES_COLS)
    keep = [c for c in SALES_COLS.values() if c in sales.columns]
    sales = sales[keep]
    sales_path = os.path.join(args.data_dir, "real_estate.parquet")
    sales.to_parquet(sales_path, index=False)
    print(f"  {len(sales):,} rows -> {sales_path}")

    print("Downloading municipal mill rates...")
    mills = pd.read_csv(MILLS_URL, low_memory=False)
    mills = _rename(mills, MILLS_COLS)
    keep = [c for c in MILLS_COLS.values() if c in mills.columns]
    mills = mills[keep]
    mills_path = os.path.join(args.data_dir, "mill_rates.parquet")
    mills.to_parquet(mills_path, index=False)
    print(f"  {len(mills):,} rows -> {mills_path}")

    print("\nReady. Next:  python ct_pipeline.py --out results_cpu.json")


if __name__ == "__main__":
    main()
