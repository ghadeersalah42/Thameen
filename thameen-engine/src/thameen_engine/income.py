"""Income approach for rented property and hotels. Every assumption is returned and can be overridden."""
import functools

import pandas as pd

from .config import ROOT

GREATER_CAIRO = {"القاهرة", "الجيزة", "القليوبية"}
RED_SEA = {"البحر الأحمر"}
RATES_URL = "https://www.kaggle.com/datasets/abdoahmed77/egypt-hotels-dataset-from-booking-com-2026"
MIN_HOTELS = 5
# our city or governorate -> the place in config/hotel_rates.csv
PLACES = {"القاهرة": "Cairo", "الجيزة": "Cairo", "القليوبية": "Cairo", "العين السخنة": "Ain Sokhna", "الغردقة": "Hurghada", "شرم الشيخ": "Sharm El Sheikh", "العلمين الجديدة": "El Alamein",
          "مارينا العلمين": "El Alamein", "الساحل الشمالي": "El Alamein", "الإسكندرية": "Alexandria", "الأقصر": "Luxor", "أسوان": "Aswan", "المنيا": "Al Minya", "أسيوط": "Assyut", "سوهاج": "Sohag", "الفيوم": "Fayoum"}


@functools.lru_cache(maxsize=1)
def _table():
    return pd.read_csv(ROOT / "config/income_assumptions.csv", encoding="utf-8")


@functools.lru_cache(maxsize=1)
def _rates():
    return pd.read_csv(ROOT / "config/hotel_rates.csv").set_index(["place", "stars"])


def advertised_rate(city, governorate, stars=None):
    """Median advertised nightly rate of hotels of this class in this place, or None where the published average is the better source.

    With a star rating: hotels of that rating in the place, or in all of Egypt where the place has fewer than MIN_HOTELS of them.
    Without one: the place's own median, only where no published average covers the area. Greater Cairo and the Red Sea have one.
    """
    t, place = _rates(), PLACES.get(city) or PLACES.get(governorate)
    if stars is None and (governorate in GREATER_CAIRO | RED_SEA):
        return None
    for where in (place, "all") if stars else (place,):
        if (where, stars or 0) in t.index and t.at[(where, stars or 0), "hotels"] >= MIN_HOTELS:
            r = t.loc[(where, stars or 0)]
            return {"low": float(r.p25), "mid": float(r["median"]), "high": float(r.p75), "unit": "EGP/night", "status": "own_data", "source_url": RATES_URL,
                    "note": f"Booking.com adverts: median of {int(r.hotels)} hotels{f' with {stars} stars' if stars else ''} in {'Egypt' if where == 'all' else where}, one room for two, one night (1 June 2026)"}
    return None


def assumptions(use_type, governorate=None, overrides=None, furnished=None, city=None, stars=None):
    t = _table()
    out = {}
    measured = "cap_rate_unfurnished" in set(t[t.use_type == use_type].parameter)  # these rows come from the adverts; without them the published yield is used
    for r in t[t.use_type == use_type].itertuples():
        name = r.parameter
        if name.startswith(("adr_", "occupancy_")):
            name, scope = name.rsplit("_", 1)
            if scope != ("cairo" if governorate in GREATER_CAIRO else "redsea" if governorate in RED_SEA else "egypt"):
                continue
        if name.startswith("cap_rate_"):  # furniture raises the rent, so furnished homes have their own yield
            name, kind = "cap_rate", name.removeprefix("cap_rate_")
            if kind != ({"yes": "furnished", "partly": "partly"}.get(furnished, "unfurnished") if measured else "published"):
                continue
        out[name] = {"low": r.low, "mid": r.mid, "high": r.high, "unit": r.unit, "status": r.status,
                     "source_url": r.source_url if isinstance(r.source_url, str) else None, "note": r.note}
    rate = advertised_rate(city, governorate, stars) if use_type == "hotel" and city else None
    if rate:
        out["adr"] = rate
    for k, v in (overrides or {}).items():
        if k not in out:
            raise ValueError(f"unknown assumption: {k}")
        v = float(v)
        if out[k]["unit"] == "ratio" and not (0 <= v < 1) or v < 0 or (k == "cap_rate" and v == 0):
            raise ValueError(f"assumption out of range: {k}")
        out[k] = {**out[k], "low": v, "mid": v, "high": v, "status": "appraiser", "source_url": None, "note": "Set by the appraiser"}
    return out


def statement(gross, a):
    """The income table of an appraisal report, at the middle of each assumption."""
    vacancy = gross * a["vacancy"]["mid"] if "vacancy" in a else 0.0
    expenses = (gross - vacancy) * a["expense_ratio"]["mid"]
    return {"gross_income": round(gross), "vacancy_allowance": round(vacancy), "operating_expenses": round(expenses),
            "net_operating_income": round(gross - vacancy - expenses), "cap_rate": a["cap_rate"]["mid"]}


def rented_value(annual_rent, a):
    """Net operating income / capitalisation rate."""
    noi = lambda vac, exp: annual_rent * (1 - vac) * (1 - exp)
    v, e, c = a["vacancy"], a["expense_ratio"], a["cap_rate"]
    return {"low": noi(v["high"], e["high"]) / c["high"], "mid": noi(v["mid"], e["mid"]) / c["mid"],
            "high": noi(v["low"], e["low"]) / c["low"], "noi": noi(v["mid"], e["mid"])}


def hotel_value(rooms, a):
    """Rooms x nightly rate x occupancy x 365, less expenses, over the capitalisation rate. Rooms revenue only."""
    noi = lambda adr, occ, exp: rooms * adr * occ * 365 * (1 - exp)
    r, o, e, c = a["adr"], a["occupancy"], a["expense_ratio"], a["cap_rate"]
    return {"low": noi(r["low"], o["low"], e["high"]) / c["high"], "mid": noi(r["mid"], o["mid"], e["mid"]) / c["mid"],
            "high": noi(r["high"], o["high"], e["low"]) / c["low"], "noi": noi(r["mid"], o["mid"], e["mid"])}
