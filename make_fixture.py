#!/usr/bin/env python
"""
Generate a synthetic dataset with the exact schema of the two CT open-data sets.

Two uses:
  1. Run the pipeline offline / in CI, with no network and no portal dependency.
  2. Smoke-test a change before spending three minutes on the real download.

    python make_fixture.py --data-dir data_fixture --rows 200000
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

TOWNS = [
    "Hartford", "West Hartford", "East Hartford", "Bloomfield", "Newington",
    "Wethersfield", "Glastonbury", "Manchester", "Farmington", "Avon",
    "Simsbury", "Windsor", "Bristol", "New Britain", "Enfield",
    "Greenwich", "Stamford", "Norwalk", "New Haven", "Waterbury",
]
TYPES = ["Single Family", "Condo", "Two Family", "Three Family", "Vacant Land",
         "Commercial", "Residential", "Apartments"]
SUFFIXES = ["ST", "RD", "AVE", "LN", "DR", "CT", "WAY", "TER"]
NAMES = ["MAIN", "OAK", "ELM", "PARK", "MAPLE", "HIGH", "CHURCH", "FARMINGTON",
         "PROSPECT", "ASYLUM", "ALBANY", "TRUMBULL"]
NON_USE = ["", "", "", "", "", "14 - Foreclosure", "25 - Other", "07 - Change in Property",
           "08 - Part Interest", "01 - Family"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_fixture")
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n = args.rows

    town = rng.choice(TOWNS, n)
    # Give towns different price levels so the aggregations produce real spread.
    base = pd.Series(town).map({t: 120_000 + 40_000 * i for i, t in enumerate(TOWNS)}).to_numpy()
    year = rng.integers(2001, 2025, n)
    drift = 1.0 + 0.035 * (year - 2001)
    noise = rng.lognormal(0.0, 0.45, n)

    sale = (base * drift * noise).round(-2)
    assessed = (sale * rng.normal(0.68, 0.10, n)).clip(1_000).round(-1)

    # Salt in the junk that exists in the real file: $1 deeds and typos.
    junk = rng.random(n) < 0.01
    sale = np.where(junk, rng.choice([0, 1, 10, 100], n), sale)

    month = rng.integers(1, 13, n)
    day = rng.integers(1, 29, n)
    date = pd.to_datetime(
        pd.DataFrame({"year": year, "month": month, "day": day}), errors="coerce"
    )

    house_no = rng.integers(1, 999, n).astype(str)
    address = pd.Series(house_no) + " " + rng.choice(NAMES, n) + " " + rng.choice(SUFFIXES, n)
    unit = rng.random(n) < 0.08
    address = np.where(unit, address + " UNIT " + rng.integers(1, 40, n).astype(str), address)

    sales = pd.DataFrame({
        "serialnumber": np.arange(n) + 10_000,
        "listyear": year,
        "daterecorded": date,
        "town": town,
        "address": address,
        "assessedvalue": assessed,
        "saleamount": sale,
        "salesratio": (assessed / np.where(sale > 0, sale, np.nan)).round(4),
        "propertytype": rng.choice(TYPES, n),
        "nonusecode": rng.choice(NON_USE, n),
        "remarks": "",
    })

    # A few exact duplicate deeds, as in the real file.
    dupes = sales.sample(frac=0.005, random_state=args.seed)
    sales = pd.concat([sales, dupes], ignore_index=True)

    mill_rows = []
    for i, t in enumerate(TOWNS):
        for gly in range(2013, 2025):
            mill_rows.append({
                "grand_list_year": gly,
                "fiscal_year": gly + 2,
                "town_code": i + 1,
                "service_district_code": 1,
                "municipality": t,
                "mill_rate_real_personal": round(25 + (i % 9) * 1.7 + (gly - 2013) * 0.35, 2),
                "mill_rate_motor_vehicle": 32.46,
                "flat_rate_fee_other_rate": np.nan,
            })
        # A special taxing district, which the pipeline must exclude.
        mill_rows.append({
            "grand_list_year": 2024, "fiscal_year": 2026, "town_code": i + 1,
            "service_district_code": 2, "municipality": f"{t} - Fire District",
            "mill_rate_real_personal": 2.5, "mill_rate_motor_vehicle": np.nan,
            "flat_rate_fee_other_rate": np.nan,
        })
    mills = pd.DataFrame(mill_rows)

    sales.to_parquet(os.path.join(args.data_dir, "real_estate.parquet"), index=False)
    mills.to_parquet(os.path.join(args.data_dir, "mill_rates.parquet"), index=False)
    print(f"fixture: {len(sales):,} sales rows, {len(mills):,} mill-rate rows -> {args.data_dir}/")


if __name__ == "__main__":
    main()
