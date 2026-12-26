"""Nearest comparables: same use and deal type, area widened step by step."""
import h3
import numpy as np
import pandas as pd

from .config import ACTIVITIES, FINISHING, MIN_COMPARABLES, NEIGHBOUR_KM, VIEW
from .data import km

WEIGHTS = {"location": 0.35, "area": 0.25, "activity": 0.15, "finishing": 0.08, "view": 0.05, "floor": 0.04, "recency": 0.08, "rooms": 0.05}


def _activities(s):
    s = pd.Series([s]).fillna("").astype(str) if not isinstance(s, pd.Series) else s.fillna("").astype(str)
    return np.column_stack([s.str.contains(p) for p in ACTIVITIES.values()])


def similarity(subject, pool, as_of):
    """0 to 1. A characteristic missing on either side is left out and the other weights are rescaled."""
    n = len(pool)
    parts = {"area": np.exp(-np.abs(np.log(pool.area_m2.to_numpy() / subject["area_m2"])))}
    dist = km(subject.get("lat", np.nan), subject.get("lon", np.nan), pool.lat, pool.lon)
    same_city = (pool.city == subject["city"]).to_numpy()
    parts["location"] = np.where(np.isnan(dist), np.where(same_city, 1.0, np.nan), np.exp(-dist / 15))
    a, b = _activities(subject.get("subtype")), _activities(pool.subtype)
    if subject.get("use_type") == "residential" and subject.get("subtype"):
        parts["activity"] = (pool.subtype == subject["subtype"]).to_numpy(float)
    elif a.any():
        union = (a | b).sum(axis=1)
        parts["activity"] = np.where(b.any(axis=1), (a & b).sum(axis=1) / np.maximum(union, 1), np.nan)
    for c, codes in (("finishing", FINISHING), ("view", VIEW)):
        if subject.get(c) in codes:
            v = pool[c].map(codes).astype(float).to_numpy()
            parts[c] = 1 - np.abs(v - codes[subject[c]]) / (len(codes) - 1)
    if subject.get("floor") is not None and subject["floor"] == subject["floor"]:
        parts["floor"] = np.exp(-np.abs(pd.to_numeric(pool.floor).to_numpy(float) - subject["floor"]) / 5)
    if subject.get("use_type") == "residential" and subject.get("rooms") is not None:
        parts["rooms"] = np.exp(-np.abs(pd.to_numeric(pool.rooms).to_numpy(float) - subject["rooms"]))
    parts["recency"] = np.exp(-np.clip((as_of - pool.listing_date).dt.days.to_numpy(), 0, None) / 365)
    total, weight = np.zeros(n), np.zeros(n)
    for k, v in parts.items():
        ok = ~np.isnan(v)
        total[ok] += WEIGHTS[k] * v[ok]
        weight[ok] += WEIGHTS[k]
    return total / weight, dist


def find(subject, rows, as_of, k=5):
    """Return (comparables, search level). Level: h3, area, neighbours or none (fewer than the minimum)."""
    pool = rows[(rows.use_type == subject["use_type"]) & (rows.deal_type == subject["deal_type"]) & (rows.listing_date <= as_of)]
    if not len(pool):
        return pool, "none"
    score, dist = similarity(subject, pool, as_of)
    pool = pool.assign(similarity=score, distance_km=dist)
    levels = []
    if subject.get("exact_location"):
        cell = h3.latlng_to_cell(subject["lat"], subject["lon"], 8)
        levels.append(("h3", (pool.h3 == cell).to_numpy()))
    same = (pool.city == subject["city"]).to_numpy()
    levels += [("area", same), ("neighbours", same | (pool.distance_km <= NEIGHBOUR_KM).to_numpy())]
    for name, m in levels:
        if m.sum() >= MIN_COMPARABLES:
            return pool[m].sort_values(["similarity", "id"], ascending=[False, True]).head(k), name
    m = levels[-1][1]
    return pool[m].sort_values("similarity", ascending=False), "none"
