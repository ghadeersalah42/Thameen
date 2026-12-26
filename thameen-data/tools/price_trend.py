"""Price change between December 2023 and 2026, from compounds advertised in both periods. Writes data/reference/price_trend.csv.

Same compound and same type of unit on both sides (3 adverts or more each), so a change in what is on offer is not read as a change in price.
Sale adverts of 2023 do not state the payment terms. Run after the pipeline: python tools/price_trend.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
q = sqlite3.connect(ROOT / "data/processed/thameen.db")
new = pd.read_sql("select city, compound, subtype, deal_type, price_per_m2 from listings where is_synthetic = 0 and price_basis = 'asking' and use_type = 'residential' "
                  "and payment_type <> 'installments' and listing_date >= '2026-01-01' and compound is not null", q)
q.close()
old = pd.read_csv(ROOT / "data/study/kaggle_property_finder_2023.csv", encoding="utf-8-sig")
old = old[old.use_type == "residential"].assign(price_per_m2=lambda d: d.price_egp / d.area_m2)
KEY = ["deal_type", "city", "compound", "subtype"]
a, b = (d.dropna(subset=KEY).assign(compound=lambda x: x.compound.str.casefold().str.strip()).groupby(KEY).price_per_m2.agg(["median", "size"]) for d in (old, new))
m = a.add_suffix("_2023").join(b.add_suffix("_2026"), how="inner").query("size_2023 >= 3 and size_2026 >= 3").reset_index()
m["change"] = m.median_2026 / m.median_2023 - 1
rows = [(deal, city, g) for (deal, city), g in m.groupby(["deal_type", "city"]) if len(g) >= 5] + [(deal, "كل المدن", g) for deal, g in m.groupby("deal_type")]
out = pd.DataFrame([dict(deal_type=d, city=c, period_from="2023-12", period_to="2026", groups=len(g), change_median=round(g.change.median(), 3), change_q25=round(g.change.quantile(.25), 3),
                         change_q75=round(g.change.quantile(.75), 3), source_url="https://www.kaggle.com/datasets/ahmed121ashraf131/property-finder-egypt-data") for d, c, g in rows])
out.to_csv(ROOT / "data/reference/price_trend.csv", index=False, encoding="utf-8-sig")
print(out.drop(columns="source_url").to_string())
