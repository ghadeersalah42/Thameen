"""Income approach for rented property and hotels. Every assumption is returned and can be overridden."""
import functools

import pandas as pd

from .config import ROOT

GREATER_CAIRO = {"القاهرة", "الجيزة", "القليوبية"}
RED_SEA = {"البحر الأحمر"}


@functools.lru_cache(maxsize=1)
def _table():
    return pd.read_csv(ROOT / "config/income_assumptions.csv", encoding="utf-8")


def assumptions(use_type, governorate=None, overrides=None, furnished=None):
    t = _table()
    out = {}
    for r in t[t.use_type == use_type].itertuples():
        name = r.parameter
        if name.startswith(("adr_", "occupancy_")):
            name, scope = name.rsplit("_", 1)
            if scope != ("cairo" if governorate in GREATER_CAIRO else "redsea" if governorate in RED_SEA else "egypt"):
                continue
        if name.startswith("cap_rate_"):  # furniture raises the rent, so furnished homes have their own yield
            name, kind = "cap_rate", name.removeprefix("cap_rate_")
            if kind != {"yes": "furnished", "partly": "partly"}.get(furnished, "unfurnished"):
                continue
        out[name] = {"low": r.low, "mid": r.mid, "high": r.high, "unit": r.unit, "status": r.status,
                     "source_url": r.source_url if isinstance(r.source_url, str) else None, "note": r.note}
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
