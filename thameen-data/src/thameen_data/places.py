"""Arabic text normalisation, city aliases and geocoding from OpenStreetMap places."""
import functools
import re

import pandas as pd

from .config import PROCESSED, ROOT

REF = ROOT / "data" / "reference"
_MAP = str.maketrans("أإآٱىةؤئ٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "اااايهوي" + "0123456789" * 2 + ".")


@functools.lru_cache(maxsize=100_000)
def normalize(s):
    """Fold spelling variants so that equal names compare equal."""
    if s is None or (isinstance(s, float) and s != s):
        return ""
    s = re.sub(r"[\u064B-\u0652\u0640]", "", str(s)).translate(_MAP).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.]", " ", s)).strip()


class Places:
    def __init__(self, osm=PROCESSED / "osm_places.parquet", points=REF / "place_points.csv"):
        df = pd.read_csv(REF / "cities.csv", encoding="utf-8-sig")
        self.governorate = dict(zip(df.city, df.governorate))
        self.alias = {normalize(n): r.city for r in df.itertuples()
                      for n in [r.city, *str(r.aliases).split(";")] if normalize(n) not in ("", "nan")}
        self.coords = self._load_coords(osm) if osm.exists() else {}
        for r in df.dropna(subset=["lat", "lon"]).itertuples():  # missing from the OSM place nodes, or sharing a name with another town (Matareya)
            self.coords[r.city] = (r.lat, r.lon)
        self.districts = {}
        if points is not None and points.exists():  # the middle of our own adverts (tools/make_place_points.py)
            for r in pd.read_csv(points, encoding="utf-8-sig", keep_default_na=False).itertuples():
                if r.district:
                    self.districts[r.city, r.district] = (r.lat, r.lon)
                else:
                    self.coords.setdefault(r.city, (r.lat, r.lon))

    def district_point(self, city, district):
        """The middle of the district's home adverts, or None."""
        return self.districts.get((city, normalize(district)))

    def _load_coords(self, osm):
        rank = {"city": 0, "town": 1, "suburb": 2, "city_district": 2}
        p = pd.read_parquet(osm)
        p = p[p.place_type.isin(rank)].assign(rank=lambda d: d.place_type.map(rank)).sort_values("rank", kind="stable")
        out = {}
        for r in p.itertuples():
            for n in (r.name_ar, r.name, r.name_en):
                key = re.sub(r"^(مدينه|city of) ", "", normalize(n))
                city = self.alias.get(key)
                if city:
                    out.setdefault(city, (r.lat, r.lon))
        return out

    def city(self, raw):
        key = normalize(raw)
        return self.alias.get(key) or self.alias.get(re.sub(r"^مدينه ", "", key))
