"""Starter layers for the GIS work, in gis/: priced points, H3 cells and the current zones. Real prices only, held-out rows left out.

Run after a data update: python tools/make_gis_layers.py (PYTHONPATH=src)
"""
import json

import h3

from thameen_engine.appraisal import Service, _ring
from thameen_engine.config import H3_RES, ROOT

OUT = ROOT / "gis"
OUT.mkdir(exist_ok=True)
s = Service()
d = s.real[(s.real.geocode_precision == "exact") & ~s.real.is_test.astype(bool)].copy()
d["h3"] = [h3.latlng_to_cell(a, b, H3_RES) for a, b in zip(d.lat, d.lon)]
d["price_per_m2"] = d.price_per_m2 * d.deal_type.map({"sale": 1, "rent": 12})  # rent per year, as everywhere in the contract
d["listing_date"] = d.listing_date.dt.date
cols = ["id", "use_type", "deal_type", "subtype", "governorate", "city", "district", "compound", "lat", "lon", "h3", "area_m2", "price_per_m2", "price_basis", "listing_date", "source_url"]
d[cols].to_csv(OUT / "points.csv", index=False, encoding="utf-8-sig")
write = lambda name, features: (OUT / name).write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), encoding="utf-8")
for (use, deal), g in d.groupby(["use_type", "deal_type"]):
    cells = []
    for c, x in g.groupby("h3"):
        cells.append({"type": "Feature", "id": c, "geometry": {"type": "Polygon", "coordinates": [_ring(c)]},
                      "properties": {"h3": c, "city": x.city.mode().iloc[0], "count": len(x), "median_ppm2": round(float(x.price_per_m2.median())), "enough": len(x) >= 5}})
    write(f"cells_{use}_{deal}.geojson", cells)
    print(use, deal, "points", len(g), "cells", len(cells), "with 5+", sum(c["properties"]["enough"] for c in cells))
for use, deal in [*d.groupby(["use_type", "deal_type"]).groups, ("land", "sale")]:
    z = s.price_geojson(use, deal)
    (OUT / f"zones_now_{use}_{deal}.geojson").write_text(json.dumps(z, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("zones", use, deal, len(z["features"]), "no geometry", sum(f["geometry"] is None for f in z["features"]))
print("points", len(d), "distinct", len(d[["lat", "lon"]].drop_duplicates()))
