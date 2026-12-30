"""Points for places without one -> data/reference/place_points.csv: the median point of our own adverts there (no prices are read).

Cities that OpenStreetMap does not name as a town (Haram, Maadi...): at least 30 adverts, half of them within 5 km of the median.
Districts of any city: at least 3 home adverts, half of them within 3 km. The North Coast is left out (a strip of 200 km), and Downtown (wrong points).
Used by clean.py for prices that name the place but give no map point, mostly land. Run after new adverts: python tools/make_place_points.py
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thameen_data.places import Places, normalize  # noqa: E402

LONG = {"الساحل الشمالي", "وسط البلد"}  # adverts tagged Downtown mostly point to Heliopolis


def middle(g, least, km):
    lat, lon = g.lat.median(), g.lon.median()
    off = 111.2 * np.hypot(g.lat - lat, (g.lon - lon) * np.cos(np.radians(lat)))
    return dict(lat=round(lat, 6), lon=round(lon, 6), adverts=len(g)) if len(g) >= least and off.median() <= km else None


if __name__ == "__main__":
    d = pd.read_sql("SELECT city, district, use_type, lat, lon FROM listings WHERE geocode_precision = 'exact' AND is_synthetic = 0",
                    sqlite3.connect(ROOT / "data/processed/thameen.db"))
    d, known, out = d[~d.city.isin(LONG)], Places(points=None).coords, []
    for city, g in d.groupby("city"):
        p = middle(g, 30, 5)
        if city not in known:
            print(city, len(g), p or "left out")
            if p:
                out.append(dict(city=city, district="", **p))
    h = d[(d.use_type == "residential") & d.district.notna()]
    for (city, district), g in h.groupby([h.city, h.district.map(normalize)]):
        p = middle(g, 3, 3)
        if p and district:
            out.append(dict(city=city, district=district, **p))
    f = pd.DataFrame(out)
    f.to_csv(ROOT / "data/reference/place_points.csv", index=False, encoding="utf-8-sig")
    print(len(f), "points,", int((f.district == "").sum()), "of them cities")
