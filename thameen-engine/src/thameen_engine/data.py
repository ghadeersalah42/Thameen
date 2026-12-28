"""Read listings and reference tables. Test rows are only returned by load_test()."""
import functools
import sys

import h3
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from sqlalchemy import create_engine, text

from .config import ACTIVITIES, BASIS, DATA_ROOT, DATABASE_URL, FINISHING, FURNISHED, H3_RES, VIEW

EARTH_KM = 6371.0
CAIRO = (30.0444, 31.2357)
LOCAL = ("metro", "main_road", "school", "hospital", "university", "mall", "park", "industrial_area")


def _query(sql, url):
    engine = create_engine(url)
    try:
        with engine.connect() as c:
            return pd.read_sql(text(sql), c)
    finally:
        engine.dispose()


def _typed(df):
    df["listing_date"] = pd.to_datetime(df.listing_date)
    for c in ("is_synthetic", "is_test"):
        df[c] = df[c].astype(bool)
    return df


def load_training(url=DATABASE_URL):
    """Everything a model or a comparable search may see. Reads the view that excludes the test set."""
    df = _typed(_query("SELECT * FROM listings_train", url))
    assert not df.is_test.any()
    return df


def load_test(url=DATABASE_URL):
    """Held-out real prices. Used by evaluate.py only, never for fitting or comparables."""
    df = _typed(_query("SELECT * FROM listings WHERE is_test", url))
    assert not df.is_synthetic.any()
    return df


def load_ranges(url=DATABASE_URL):
    return _query("SELECT * FROM price_ranges", url)


@functools.lru_cache(maxsize=1)
def places():
    """City names, aliases and centres from the data project."""
    src = str(DATA_ROOT / "src")
    if src not in sys.path:
        sys.path.append(src)
    missing = [f for f in ("osm_places.parquet", "osm_poi.parquet") if not (DATA_ROOT / "data/processed" / f).exists()]
    if missing:  # without them nearby cities and services vanish from the answers with no sign that anything is wrong
        raise FileNotFoundError(f"missing in {DATA_ROOT / 'data/processed'}: {', '.join(missing)}")
    from thameen_data.places import Places
    return Places()


@functools.lru_cache(maxsize=1)
def _density():
    g = pd.read_csv(DATA_ROOT / "data/reference/governorates.csv", encoding="utf-8-sig")
    return dict(zip(g.governorate, g.density_per_km2))


@functools.lru_cache(maxsize=None)
def _tree(category):
    poi = _poi()
    p = poi[poi.category == category]
    return BallTree(np.radians(p[["lat", "lon"]].to_numpy()), metric="haversine")


@functools.lru_cache(maxsize=1)
def _poi():
    return pd.read_parquet(DATA_ROOT / "data/processed/osm_poi.parquet", columns=["category", "lat", "lon"])


def km(lat1, lon1, lat2, lon2):
    a1, o1, a2, o2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def _nearest(category, lat, lon):
    out = np.full(len(lat), np.nan)
    ok = ~(np.isnan(lat) | np.isnan(lon))
    if ok.any():  # adverts of one compound share a point, so look each point up once
        points, back = np.unique(np.c_[lat[ok], lon[ok]], axis=0, return_inverse=True)
        out[ok] = (_tree(category).query(np.radians(points))[0][:, 0] * EARTH_KM)[back.ravel()]
    return out


def add_features(df):
    """Property and GIS features that do not depend on any price.

    Distances to schools, metro and roads are only computed for exact coordinates: a city centre says
    nothing about how close one plot is to a road.
    """
    d = df.reset_index(drop=True).copy()
    num = lambda c: pd.to_numeric(d[c], errors="coerce").astype(float) if c in d else pd.Series(np.nan, d.index)
    f = pd.DataFrame({"log_area": np.log(num("area_m2")), "rooms": num("rooms"), "bathrooms": num("bathrooms"), "floor": num("floor"),
                      "building_age": num("building_age"), "outdoor": np.log1p(num("outdoor_area_m2") / num("area_m2")), "lat": num("lat"), "lon": num("lon")}, index=d.index)
    for name, codes in (("finishing", FINISHING), ("view", VIEW), ("furnished", FURNISHED), ("price_basis", BASIS)):
        f[name] = d[name].map(codes).astype(float) if name in d else np.nan
    f["days"] = (d.listing_date - pd.Timestamp("2026-01-01")).dt.days.astype(float)
    sub = d.subtype.fillna("").astype(str)
    for k, pat in ACTIVITIES.items():
        f[f"act_{k}"] = sub.str.contains(pat).astype(float)
    lat, lon = f.lat.to_numpy(), f.lon.to_numpy()
    f["km_cairo"] = km(lat, lon, *CAIRO)
    f["km_coast"] = _nearest("coast", lat, lon)
    f["density"] = d.governorate.map(_density()).astype(float)
    exact = (d.geocode_precision == "exact").to_numpy()
    for c in LOCAL:
        v = np.full(len(d), np.nan)
        if exact.any():
            v[exact] = _nearest(c, lat[exact], lon[exact])
        f[f"km_{c}"] = v
    d["h3"] = [h3.latlng_to_cell(a, o, H3_RES) if e and a == a else None for a, o, e in zip(lat, lon, exact)]
    return d, f
