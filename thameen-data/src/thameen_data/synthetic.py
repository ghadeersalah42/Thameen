"""Synthetic listings and government files.

Real part: the city index, from collected government offers.
Assumed part: price levels per use type and every effect size below (see synthetic_assumptions.csv).
Synthetic rows exist to exercise the system. They must never be used to report accuracy.
"""
import numpy as np
import pandas as pd

from .clean import held_out
from .places import REF

FINISH = {"none": -0.15, "semi": -0.07, "full": 0.0, "luxury": 0.18}
VIEW = {"street": 0.0, "garden": 0.05, "main_road": 0.03, "water": 0.15}
SUBTYPE = {"residential": ["شقة", "دوبلكس", "فيلا"], "commercial": ["محل", "صيدلية"], "office": ["مكتب", "عيادة"],
           "industrial": ["مصنع", "ورشة", "مخزن"], "hotel": ["فندق"], "land": ["أرض سكنية", "أرض تجارية", "أرض صناعية"]}
ROOM_M2 = {"residential": 40, "hotel": 45}
AS_OF = pd.Timestamp("2026-12-01")  # fixed, so daily runs produce the same rows
ANNUAL_GROWTH = 0.14  # CAPMAS headline inflation, November 2026: 14.1%


def city_index():
    """Relative price level per city from commercial government land offers, damped by a square root.

    Held-out test rows are excluded, so test prices never reach the training data.
    """
    g = pd.read_csv(REF / "gov_offers.csv", encoding="utf-8-sig")
    g = g[(g.use_type == "land") & g.activity.str.contains("تجاري") & ~held_out(g)]
    med = g.groupby("city").price_per_m2.median()
    return np.sqrt(med / med.median())


def generate(places, n=6000, seed=42, today=AS_OF):
    rng = np.random.default_rng(seed)
    base = pd.read_csv(REF / "synthetic_assumptions.csv").set_index("use_type")
    idx = city_index()
    cities = [c for c in idx.index if c in places.coords]
    use = rng.choice(base.index, n, p=[0.45, 0.15, 0.12, 0.10, 0.05, 0.13])
    city = rng.choice(cities, n)
    deal = np.where(rng.random(n) < 0.7, "sale", "rent")
    days = rng.integers(0, 365, n)
    b = base.loc[use]
    area = np.round(b.area_median.to_numpy() * np.exp(rng.normal(0, 0.45, n)), 1)
    built = use != "land"
    interior = np.isin(use, ["residential", "commercial", "office"])
    finishing = np.where(interior, rng.choice(list(FINISH), n), None)
    view = np.where(built, rng.choice(list(VIEW), n, p=[0.55, 0.25, 0.15, 0.05]), None)
    floor = np.where(np.isin(use, ["residential", "office"]), rng.integers(0, 12, n), np.nan)
    age = np.where(built, rng.integers(0, 35, n), np.nan)
    lat0, lon0 = np.array([places.coords[c] for c in city]).T
    dy, dx = rng.normal(0, 2.0, (2, n))  # km from the city centre
    dist = np.hypot(dx, dy)

    log_ppm2 = (np.log(b.base_sale_ppm2.to_numpy() * idx.loc[city].to_numpy())
                - 0.08 * np.log(area / b.area_median.to_numpy())
                + np.array([FINISH.get(f, 0) for f in finishing]) + np.array([VIEW.get(v, 0) for v in view])
                - 0.006 * np.nan_to_num(age) - 0.04 * dist
                - np.log1p(ANNUAL_GROWTH) * days / 365 + rng.normal(0, 0.10, n))
    factor = np.where(deal == "rent", b.annual_yield.to_numpy() / 12, 1.0)
    cash = np.exp(log_ppm2) * area * factor
    inst = (deal == "sale") & (rng.random(n) < 0.3)
    years = np.where(inst, rng.integers(3, 9, n), np.nan)
    price = np.round(np.where(inst, cash * (1 + 0.06 * np.nan_to_num(years)), cash), 0)
    rooms = [max(1, round(a / ROOM_M2[u])) if u in ROOM_M2 else np.nan for a, u in zip(area, use)]
    return pd.DataFrame({
        "source_url": [f"synthetic:{seed}:{i}" for i in range(n)], "collected_at": today,
        "listing_date": today - pd.to_timedelta(days, unit="D"), "deal_type": deal, "price_basis": "asking",
        "price_egp": price, "payment_type": np.where(inst, "installments", "cash"),
        "down_payment": np.where(inst, np.round(price * 0.15), np.nan), "installment_years": years,
        "use_type": use, "subtype": [rng.choice(SUBTYPE[u]) for u in use], "area_m2": area, "rooms": rooms,
        "bathrooms": [max(1, r // 2) if u == "residential" else np.nan for r, u in zip(rooms, use)],
        "floor": floor, "finishing": finishing, "view": view, "building_age": age, "city": city,
        "lat": np.round(lat0 + dy / 111.32, 6),
        "lon": np.round(lon0 + dx / (111.32 * np.cos(np.radians(lat0))), 6), "is_synthetic": True})


def government_files(listings, share=0.3, seed=42):
    """Imitation of a tax-authority property file, linked to synthetic listings. No owner data."""
    s = listings[listings.is_synthetic].sort_values("id").sample(frac=share, random_state=seed)
    rng = np.random.default_rng(seed)
    y = pd.read_csv(REF / "synthetic_assumptions.csv").set_index("use_type").annual_yield
    annual = np.where(s.deal_type == "rent", s.pv_price_egp * 12, s.pv_price_egp * s.use_type.map(y))
    return pd.DataFrame({
        "file_no": [f"SYN-{i:06d}" for i in range(1, len(s) + 1)], "listing_id": s.id.to_numpy(),
        "address": (s.city + "، " + s.governorate).to_numpy(), "use_type": s.use_type.to_numpy(),
        "area_m2": s.area_m2.to_numpy(), "previous_annual_rental_value": np.round(annual * rng.uniform(0.3, 0.8, len(s))),
        "assessment_year": rng.choice([2019, 2021, 2024], len(s)), "is_synthetic": True})
