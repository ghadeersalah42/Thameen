"""Residential yield measured from our own prices: yearly rent per m2 / sale price per m2 in the same compound, unit type and size band.

    python tools/measure_yields.py

Only adverts since SINCE count, so rents and prices are of the same period. Rows of the held-out test set and synthetic rows are left out. Rents of furnished homes are shown apart: furniture raises the rent.
The net yield uses the vacancy and expenses of config/income_assumptions.csv, the same ones the engine takes off the rent.
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thameen_engine import income  # noqa: E402
from thameen_engine.config import DATA_ROOT  # noqa: E402

SINCE = "2026-01-01"
MIN_ROWS = 5  # adverts of each kind in a cell


def load(db=DATA_ROOT / "data/processed/thameen.db"):
    with sqlite3.connect(db) as c:
        d = pd.read_sql("SELECT city, district, compound, subtype, area_m2, deal_type, price_per_m2, furnished FROM listings WHERE use_type = 'residential' AND NOT is_synthetic AND NOT is_test AND listing_date >= ?", c, params=[SINCE])
    d["band"] = pd.cut(d.area_m2, [0, 70, 100, 140, 200, 300, 1e9]).astype(str)
    d["subtype"] = d.subtype.fillna("-")
    return d


def yields(d, place="compound", furnished=None):
    """furnished: yes, partly, or None for homes not marked as either."""
    rent = (d.furnished == furnished) if furnished else ~d.furnished.isin(["yes", "partly"])
    d = d[((d.deal_type == "sale") | rent) & d[place].notna()]
    g = d.groupby(["city", place, "subtype", "band", "deal_type"]).price_per_m2.agg(["median", "size"]).unstack()
    g = g[(g["size"]["sale"] >= MIN_ROWS) & (g["size"]["rent"] >= MIN_ROWS)]["median"]
    return 12 * g["rent"] / g["sale"]


if __name__ == "__main__":
    d = load()
    a = income.assumptions("residential")
    keep = (1 - a["vacancy"]["mid"]) * (1 - a["expense_ratio"]["mid"])
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    for name, y in (("compound, unfurnished", yields(d)), ("compound, partly furnished", yields(d, furnished="partly")), ("compound, furnished", yields(d, furnished="yes")), ("district, unfurnished", yields(d, "district"))):
        print(f"{name}: {len(y)} cells in {y.index.get_level_values('city').nunique()} cities, gross {y.quantile(q).round(4).tolist()}, net {(y * keep).quantile(q).round(4).tolist()}")
    # Check: yield from some cities, rents of the others
    y, rows = yields(d), []
    for city, own in y.groupby("city"):
        rest = y[y.index.get_level_values("city") != city].median()
        rows.append((city, len(own), round(rest / own.median(), 3), round(0.06 / keep / own.median(), 3)))
    t = pd.DataFrame(rows, columns=["city", "cells", "measured/actual", "old 6% net/actual"])
    print(t.sort_values("cells", ascending=False).to_string(index=False))
    print("median of cities:", t[["measured/actual", "old 6% net/actual"]].median().to_dict())
