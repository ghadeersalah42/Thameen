"""One-off: Kaggle set abdoahmed77/egypt-hotels-dataset-from-booking-com-2026 -> config/hotel_rates.csv.

Approved by the team leader on 2026-12-28. Run: python hotel_rates.py ZIP
Advertised price of one room for two adults for one night, 1 June 2026, read from Booking.com on 9 May 2026. Hotels and resorts only.
Only medians and quartiles are kept: no hotel names and no links. stars 0 = all hotels of the place, place "all" = every place together.
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

h = pd.read_csv(zipfile.ZipFile(sys.argv[1]).open("all_egypt_hotels.csv"))
h = h[h.property_type.isin(["Hotel", "Resort"]) & h.currency.eq("EGP") & h.num_adults.eq(2) & h.num_nights.eq(1)].drop_duplicates("hotel_url")
rows = []
for place, g in [*h.groupby("city"), ("all", h)]:
    for stars, s in [(0, g), *g.groupby("star_rating")]:
        q = s.price.quantile([0.25, 0.5, 0.75]).round().astype(int).tolist()
        rows.append((place, int(stars), len(s), *q))
out = pd.DataFrame(rows, columns=["place", "stars", "hotels", "p25", "median", "p75"])
out.to_csv(Path(__file__).resolve().parents[1] / "config/hotel_rates.csv", index=False)
print(out[out.stars.isin([0, 3, 4, 5])].to_string())
