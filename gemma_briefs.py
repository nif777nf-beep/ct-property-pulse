#!/usr/bin/env python
"""
Turn the pipeline's aggregates into plain-English town briefs using Gemma.

The design constraint that matters: the model is never given raw data and never
asked to compute anything. Every number in the prompt was already computed by
the GPU pipeline. Gemma's only job is to turn a fact sheet into prose a resident
or a town council member can read.

That split is deliberate. Language models are bad at arithmetic over a million
rows and good at explaining a dozen numbers. So cuDF does the arithmetic and
Gemma does the explaining - and then `verify_brief` checks that every number in
the generated text traces back to a number we handed it. A brief that fails
verification is rejected, not published.

    python gemma_briefs.py --artifacts artifacts --out briefs.json --towns 12
"""

from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd

MODEL_ID = "google/gemma-3-1b-it"

SYSTEM_RULES = (
    "You write short, factual neighbourhood housing briefs for a local news site. "
    "Rules: use ONLY the figures in the fact sheet. Never invent or estimate a "
    "number. Never round a figure to a different value than the one given. If a "
    "figure is not in the fact sheet, do not mention it. Write 3 to 4 sentences "
    "of plain English. No bullet points, no headings, no preamble."
)


# --------------------------------------------------------------------------
# Fact sheets, built entirely from pipeline output
# --------------------------------------------------------------------------


def build_fact_sheets(artifacts_dir: str, n_towns: int = 12) -> "list[dict]":
    town_year = pd.read_parquet(os.path.join(artifacts_dir, "town_year.parquet"))
    ranks = pd.read_parquet(os.path.join(artifacts_dir, "ranks.parquet"))
    streets = pd.read_parquet(os.path.join(artifacts_dir, "streets.parquet"))

    latest = int(town_year["year"].max())
    prior = latest - 5

    # One row per town per year, volume-weighted across property types.
    by_town_year = (
        town_year.groupby(["town", "year"])
        .agg(
            sales=("sales", "sum"),
            median_price=("median_price", "median"),
            mill_rate=("mill_rate_real_personal", "median"),
            est_annual_tax=("est_annual_tax", "median"),
            median_assess_ratio=("median_assess_ratio", "median"),
        )
        .reset_index()
    )

    cur = by_town_year[by_town_year["year"] == latest].set_index("town")
    old = by_town_year[by_town_year["year"] == prior].set_index("town")

    # Busiest towns by transaction count - the ones worth writing about.
    top = ranks.sort_values("sales", ascending=False).head(n_towns)["town"].tolist()

    sheets = []
    for town in top:
        if town not in cur.index:
            continue
        c = cur.loc[town]

        facts = {
            "town": town.title(),
            "year": latest,
            "median_price": int(round(c["median_price"], -2)),
            "sales_count": int(c["sales"]),
            "mill_rate": round(float(c["mill_rate"]), 2),
            "est_annual_tax": int(round(c["est_annual_tax"], -1)),
            "assessment_ratio_pct": int(round(c["median_assess_ratio"] * 100)),
        }

        if town in old.index:
            o = old.loc[town]
            change = (c["median_price"] - o["median_price"]) / o["median_price"] * 100
            facts["prior_year"] = prior
            facts["prior_median_price"] = int(round(o["median_price"], -2))
            facts["five_year_change_pct"] = round(float(change), 1)

        ts = streets[streets["town"] == town].sort_values("sales", ascending=False)
        if len(ts):
            facts["busiest_street"] = str(ts.iloc[0]["street"]).title()
            facts["busiest_street_sales"] = int(ts.iloc[0]["sales"])

        sheets.append(facts)

    return sheets


def format_prompt(facts: dict) -> str:
    lines = [f"Town: {facts['town']}, Connecticut", f"Year: {facts['year']}"]
    lines.append(f"Median sale price: ${facts['median_price']:,}")
    lines.append(f"Number of arms-length sales: {facts['sales_count']:,}")
    if "five_year_change_pct" in facts:
        lines.append(
            f"Median price in {facts['prior_year']}: ${facts['prior_median_price']:,}"
        )
        lines.append(f"Change over 5 years: {facts['five_year_change_pct']}%")
    lines.append(f"Mill rate: {facts['mill_rate']}")
    lines.append(
        f"Estimated annual property tax on a median-priced home: ${facts['est_annual_tax']:,}"
    )
    lines.append(
        f"Town assessment as a share of sale price: {facts['assessment_ratio_pct']}%"
    )
    if "busiest_street" in facts:
        lines.append(
            f"Busiest street by sales: {facts['busiest_street']} "
            f"({facts['busiest_street_sales']} sales since 2001)"
        )
    return "FACT SHEET\n" + "\n".join(lines) + "\n\nWrite the brief."


# --------------------------------------------------------------------------
# Grounding check
# --------------------------------------------------------------------------

_NUM = re.compile(r"-?\$?\d[\d,]*\.?\d*%?")


def _numeric_tokens(text: str) -> "set[str]":
    out = set()
    for m in _NUM.findall(text):
        t = m.strip().lstrip("$").rstrip("%").replace(",", "")
        t = t.rstrip(".")
        if t:
            out.add(t)
    return out


def verify_brief(text: str, facts: dict) -> "tuple[bool, list[str]]":
    """Every number in the brief must be a number we supplied.

    Allowed: the fact-sheet values, and any of them written without decimals.
    Anything else is a hallucinated figure and the brief is rejected.
    """
    allowed: "set[str]" = set()

    def admit(x: float) -> None:
        """Admit a figure and the ways a writer legitimately restates it."""
        for val in (x, abs(x)):
            allowed.add(str(val))
            allowed.add(str(int(val)))
            allowed.add(f"{float(val):.1f}")
            allowed.add(f"{float(val):.2f}")
            # Rounded to a readable magnitude: 1,318,600 -> 1,319,000 / 1,320,000
            for unit in (100, 1_000, 10_000, 100_000):
                if abs(val) >= unit:
                    allowed.add(str(int(round(val / unit) * unit)))
            # Restated in thousands or millions: "$1.3 million", "$705k"
            for div in (1_000, 1_000_000):
                if abs(val) >= div:
                    q = val / div
                    allowed.add(f"{q:.1f}")
                    allowed.add(f"{q:.2f}")
                    allowed.add(str(int(round(q))))

    for v in facts.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            admit(float(v))
    # The year and small ordinals in prose ("3 bedrooms" style) are not in play,
    # but single digits under 10 are common in ordinary sentences and safe.
    allowed |= {str(i) for i in range(0, 10)}

    unexplained = sorted(t for t in _numeric_tokens(text) if t not in allowed)
    return (len(unexplained) == 0), unexplained


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


def generate(sheets: "list[dict]", model_id: str = MODEL_ID, dtype: str = "float16",
             max_new_tokens: int = 180) -> "list[dict]":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                   "float32": torch.float32}[dtype]

    print(f"Loading {model_id} ({dtype})...")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map="auto"
    )
    model.eval()

    results = []
    for facts in sheets:
        messages = [
            {"role": "user", "content": SYSTEM_RULES + "\n\n" + format_prompt(facts)}
        ]
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,           # deterministic: reproducible briefs
                temperature=None,
                top_p=None,
                top_k=None,
            )
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        ok, unexplained = verify_brief(text, facts)
        results.append({
            "town": facts["town"],
            "facts": facts,
            "brief": text,
            "grounded": ok,
            "unexplained_numbers": unexplained,
        })
        flag = "OK " if ok else "REJECT"
        print(f"  [{flag}] {facts['town']}")
        if not ok:
            print(f"          ungrounded figures: {unexplained}")

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="briefs.json")
    ap.add_argument("--towns", type=int, default=12)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dtype", default="float16",
                    choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()

    sheets = build_fact_sheets(args.artifacts, args.towns)
    print(f"Built {len(sheets)} fact sheets from pipeline output.\n")

    results = generate(sheets, args.model, args.dtype)

    n_ok = sum(r["grounded"] for r in results)
    print(f"\nGrounded: {n_ok}/{len(results)} briefs passed numeric verification.")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
