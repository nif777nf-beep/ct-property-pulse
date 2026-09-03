#!/usr/bin/env python
"""
Turn the pipeline's aggregates into plain-English town briefs using Gemma.

The design constraint that matters: the model is never given raw data and never
asked to compute anything. Every number in the prompt was already computed by
the GPU pipeline. Gemma's only job is to turn a fact sheet into prose a resident
or a town council member can read.

That split is deliberate. Language models are bad at arithmetic over a million
rows and good at explaining a dozen numbers. So cuDF does the arithmetic and
Gemma does the explaining - and then `verify_brief` checks the result.

The verification has two layers, because the first one on its own is not enough
and finding that out was the interesting part of this project:

  1. *Traceability.* Every number in the brief must be a number we handed it.
     This catches invented figures.
  2. *Units.* A number written as a percentage must match a fact that IS a
     percentage; a number written with a dollar sign must match a dollar fact.

Layer 1 alone passed 9 of 12 briefs that were plainly wrong. Gemma 3 1B does not
invent numbers - it takes real ones and attaches them to the wrong concept, most
often reporting the mill rate (dollars per $1,000 of assessed value) as though it
were a percentage of the sale price. Every figure traced; every sentence false.
Layer 2 catches that class. Neither layer catches a wrong claim built from a
correctly-united number, so the fact sheet is also written to remove the
ambiguities the model kept falling into - see `format_prompt`.

    python gemma_briefs.py --artifacts artifacts --out briefs.json --towns 12
"""

from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd

MODEL_ID = "google/gemma-3-1b-it"

# The dataset starts in 2001 and the prompt says so, so it is a supplied figure
# like any other. Left out of the fact sheet, it was the only thing the original
# verifier ever rejected - three false positives and no true ones.
DATA_START_YEAR = 2001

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
            "data_start_year": DATA_START_YEAR,
        }

        # Pre-computed so the model never has to derive it. Asked to relate a tax
        # figure to a price, Gemma reached for whichever percentage was nearest -
        # usually the assessment ratio or the mill rate. Hand it the real one.
        if facts["median_price"]:
            facts["effective_tax_pct"] = round(
                facts["est_annual_tax"] / facts["median_price"] * 100, 2)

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
        # Spelled out as the STARTING point. Given "Median price in 2019", the
        # model wrote that prices "reached $237,700 in 2019" - the direction of
        # travel reversed.
        lines.append(
            f"Median price five years earlier, in {facts['prior_year']} "
            f"(the starting point, before the change below): "
            f"${facts['prior_median_price']:,}"
        )
        lines.append(
            f"Change from {facts['prior_year']} to {facts['year']}: "
            f"{facts['five_year_change_pct']}% (an increase if positive)"
        )
    # "Mill rate: 44.78" invited "the tax rate is 44.78%", which is off by 10x
    # and simply false. Name the unit, and say what it is not.
    lines.append(
        f"Mill rate: {facts['mill_rate']} dollars of tax per $1,000 of assessed "
        f"value. This is NOT a percentage and must not be written as one."
    )
    lines.append(
        f"Estimated annual property tax on a median-priced home: ${facts['est_annual_tax']:,}"
    )
    if "effective_tax_pct" in facts:
        lines.append(
            f"That tax as a share of the sale price: {facts['effective_tax_pct']}% "
            f"(this is the only figure that is a share of the sale price)"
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

# A number, with whatever marks it as a dollar amount or a percentage.
_NUM = re.compile(r"(\$)?(\d[\d,]*(?:\.\d+)?)\s*(%|percent\b)?", re.I)

# What kind of quantity each fact is. The verifier reads units off these names,
# so a new fact key needs a home here or it falls through to "other" and is
# accepted in any form.
_USD_KEYS = {"median_price", "prior_median_price", "est_annual_tax"}
_YEAR_KEYS = {"year", "prior_year", "data_start_year"}


def _unit_of(key: str) -> str:
    if key in _YEAR_KEYS:
        return "year"
    if key == "mill_rate":
        return "mill"          # dollars per $1,000 - emphatically not a percent
    if key.endswith("_pct"):
        return "pct"
    if key in _USD_KEYS:
        return "usd"
    if key.endswith("_count") or key.endswith("_sales"):
        return "count"
    return "other"


def _written_unit(dollar: str, pct: str) -> str:
    if dollar:
        return "usd"
    if pct:
        return "pct"
    return "bare"


def _compatible(written: str, fact_units: "set[str]") -> bool:
    """Can a number written this way legitimately be this fact?

    A bare number is fine as anything - "the mill rate is 44.78" is correct, and
    so is "781 sales" or "in 2019". The marks are what carry a claim: writing a
    mill rate as "44.78%" states something false about the world, and so does
    putting a dollar sign on a percentage.
    """
    if written == "bare":
        return True
    if written == "usd":
        # A mill rate is genuinely denominated in dollars - "$44.98 per $1,000 of
        # assessed value" is the correct way to write one, and the first version
        # of this rule rejected exactly that sentence. The falsehood is calling a
        # mill rate a percentage, not putting a dollar sign on it.
        return bool(fact_units & {"usd", "mill"})
    if written == "pct":
        return "pct" in fact_units
    return True


def _restatements(x: float) -> "list[str]":
    """The ways a writer legitimately restates one figure."""
    out = []
    for val in (x, abs(x)):
        out += [str(val), str(int(val)), f"{float(val):.1f}", f"{float(val):.2f}"]
        # Rounded to a readable magnitude: 1,318,600 -> 1,319,000 / 1,320,000
        for unit in (100, 1_000, 10_000, 100_000):
            if abs(val) >= unit:
                out.append(str(int(round(val / unit) * unit)))
        # Restated in thousands or millions: "$1.3 million", "$705k"
        for div in (1_000, 1_000_000):
            if abs(val) >= div:
                q = val / div
                out += [f"{q:.1f}", f"{q:.2f}", str(int(round(q)))]
    return out


def verify_brief(text: str, facts: dict) -> "tuple[bool, list[str], list[str]]":
    """Check the brief against the fact sheet on two axes.

    Returns (ok, unexplained, misused).

    `unexplained` - a figure that is not one of ours at all. An invention.
    `misused`     - one of our figures, written in a unit it does not have.
                    "the tax rate is 44.98%" where 44.98 is a mill rate.

    The second list is the one that matters. Layer 1 on its own passed 9 of 12
    briefs that misstated the tax rate; every number in them was real.
    """
    allowed: "dict[str, set[str]]" = {}

    def admit(value: float, unit: str) -> None:
        for form in _restatements(value):
            allowed.setdefault(form, set()).add(unit)

    for k, v in facts.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            admit(float(v), _unit_of(k))
    # Single digits are ordinary sentence furniture and carry no claim.
    for i in range(10):
        allowed.setdefault(str(i), set()).add("other")

    # Structural constants, not data. The prompt now tells the model to describe
    # the mill rate as "dollars of tax per $1,000 of assessed value", so a brief
    # that follows that instruction contains a 1,000 that is not a fact about any
    # town - and the self-test caught the verifier rejecting the one correctly
    # worded mill-rate sentence. Admitted as dollars, which does leave a narrow
    # hole: a brief claiming a tax of exactly "$1,000" would pass. Worth it to
    # avoid punishing the phrasing we asked for.
    allowed.setdefault("1000", set()).update({"usd", "other"})
    allowed.setdefault("100", set()).add("other")

    unexplained: "list[str]" = []
    misused: "list[str]" = []
    for dollar, raw, pct in _NUM.findall(text):
        token = raw.replace(",", "").rstrip(".")
        if not token:
            continue
        written = _written_unit(dollar, pct)
        units = allowed.get(token)
        if units is None:
            unexplained.append(token)
        elif not _compatible(written, units):
            shown = f"${token}" if written == "usd" else f"{token}%"
            misused.append(f"{shown} (is {'/'.join(sorted(units))}, not {written})")

    return (not unexplained and not misused,
            sorted(set(unexplained)), sorted(set(misused)))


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

        ok, unexplained, misused = verify_brief(text, facts)
        results.append({
            "town": facts["town"],
            "facts": facts,
            "brief": text,
            "grounded": ok,
            "unexplained_numbers": unexplained,
            "misused_numbers": misused,
        })
        flag = "OK " if ok else "REJECT"
        print(f"  [{flag}] {facts['town']}")
        if unexplained:
            print(f"          not ours: {unexplained}")
        if misused:
            print(f"          wrong unit: {misused}")

    return results


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
# Cases taken verbatim from run 20260903-125141, where the traceability-only
# verifier passed every one of the wrong ones. Run: python gemma_briefs.py --selftest


_SELFTEST_FACTS = {
    "town": "Waterbury", "year": 2024, "median_price": 375000,
    "sales_count": 921, "mill_rate": 44.98, "est_annual_tax": 7250,
    "assessment_ratio_pct": 43, "prior_year": 2019,
    "prior_median_price": 140000, "five_year_change_pct": 167.9,
    "busiest_street": "Baldwin St", "busiest_street_sales": 310,
    "data_start_year": 2001, "effective_tax_pct": 1.93,
}


def _selftest() -> int:
    f = _SELFTEST_FACTS
    cases = [
        # (text, should_pass, what it is testing)
        ("Waterbury's median sale price was $375,000 across 921 sales.",
         True, "plain restatement of supplied figures"),
        ("The mill rate is 44.98 dollars per $1,000 of assessed value.",
         True, "mill rate written bare - correct, must not be rejected"),
        ("The town's mill rate is $44.98 per $1,000 of assessed value.",
         True, "mill rate with a dollar sign - also correct, also must not be rejected"),
        ("Waterbury's property tax rate is 44.98%.",
         False, "THE BUG: mill rate written as a percentage"),
        ("That tax is 1.93% of the sale price.",
         True, "the real share-of-price figure, correctly united"),
        ("Prices rose 167.9% from 2019.",
         True, "a percentage fact written as a percentage"),
        ("Baldwin St has seen 310 sales since 2001.",
         False if "data_start_year" not in f else True,
         "2001 comes from the prompt and is now a supplied fact"),
        ("The median price was $412,000.",
         False, "an invented figure"),
        ("The assessment ratio is 43%.",
         True, "a genuine percentage fact"),
        ("Annual tax came to $43.",
         False, "a percentage fact wearing a dollar sign"),
    ]
    failures = 0
    for text, want, why in cases:
        ok, unexplained, misused = verify_brief(text, f)
        mark = "ok  " if ok == want else "FAIL"
        if ok != want:
            failures += 1
        print(f"  [{mark}] expected {'pass' if want else 'reject'}: {why}")
        if ok != want or not ok:
            print(f"         not-ours={unexplained} wrong-unit={misused}")
    print(f"\n{len(cases) - failures}/{len(cases)} self-test cases behaved as expected.")
    return 1 if failures else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="briefs.json")
    ap.add_argument("--towns", type=int, default=12)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dtype", default="float16",
                    choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--selftest", action="store_true",
                    help="exercise verify_brief on known-good and known-bad text")
    ap.add_argument("--reverify", metavar="BRIEFS_JSON",
                    help="re-run verification over briefs already generated and "
                         "rewrite their verdicts in place. The verdicts are a pure "
                         "function of the text and the fact sheet, so improving the "
                         "verifier does not need another GPU run.")
    args = ap.parse_args()

    if args.selftest:
        raise SystemExit(_selftest())

    if args.reverify:
        briefs = json.load(open(args.reverify))
        changed = 0
        for b in briefs:
            was = b.get("grounded")
            ok, unexplained, misused = verify_brief(b["brief"], b["facts"])
            b["grounded"] = ok
            b["unexplained_numbers"] = unexplained
            b["misused_numbers"] = misused
            if was != ok:
                changed += 1
                print(f"  {b['town']}: {was} -> {ok}")
        with open(args.reverify, "w") as f:
            json.dump(briefs, f, indent=2)
        n_ok = sum(b["grounded"] for b in briefs)
        print(f"\n{n_ok}/{len(briefs)} pass ({changed} verdict(s) changed). "
              f"Rewrote {args.reverify}")
        raise SystemExit(0)

    sheets = build_fact_sheets(args.artifacts, args.towns)
    print(f"Built {len(sheets)} fact sheets from pipeline output.\n")

    results = generate(sheets, args.model, args.dtype)

    n_ok = sum(r["grounded"] for r in results)
    n_inv = sum(1 for r in results if r["unexplained_numbers"])
    n_mis = sum(1 for r in results if r["misused_numbers"])
    print(f"\nVerified: {n_ok}/{len(results)} briefs passed.")
    print(f"  {n_inv} contained a figure that is not ours (invented)")
    print(f"  {n_mis} contained one of our figures in the wrong unit")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
