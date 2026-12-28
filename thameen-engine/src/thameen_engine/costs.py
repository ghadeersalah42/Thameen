"""Cost approach for factories: land under a one-storey building plus building it new, less wear. A check only.

Homes, shops and offices are left out: published building costs for them differ too much, and a unit's share of the land is not known.
"""
import functools

import pandas as pd

from .config import ROOT


@functools.lru_cache(maxsize=1)
def _table():
    return pd.read_csv(ROOT / "config/cost_assumptions.csv", encoding="utf-8")


def new_building(use_type, city, area_m2, age=None):
    """Low, middle and high cost of a similar building with its land, or None where a price is missing. `age` in years wears the building, never the land."""
    t = _table()
    t = t[(t.use_type == use_type) & (t.city.isna() | (t.city == city))].set_index("parameter")
    if not {"land", "build", "coverage", "life_years"} <= set(t.index):
        return None
    left = 1 - min((age or 0) / t.at["life_years", "mid"], 1)
    # a smaller built share means more land under each metre of building, so the ends are crossed
    per_m2 = {k: t.at["land", k] / t.at["coverage", c] + t.at["build", k] * left for k, c in (("low", "high"), ("mid", "mid"), ("high", "low"))}
    land, build = t.at["land", "mid"] / t.at["coverage", "mid"], t.at["build", "mid"]
    worn = (f"، بعد إهلاك {100 * (1 - left):.0f}% للمبنى", f", after {100 * (1 - left):.0f}% wear of the building") if age else ("، كمبنى جديد لأن سنة البناء غير مدخلة", ", as a new building because no year built was given") if age is None else ("", "")
    note = {"ar": f"أرض {land:,.0f} + بناء {build:,.0f} جنيه لكل م² مباني{worn[0]}. على فرض دور واحد يغطي نصف الأرض. أرقام استرشادية يراجعها المقيّم",
            "en": f"Land {land:,.0f} + building {build:,.0f} EGP per built m²{worn[1]}. Assumes one storey over half the plot. Indicative figures for the appraiser to review"}
    return {**{f"value_{k}": v * area_m2 for k, v in per_m2.items()}, "note": note, "urls": list(t.source_url.dropna().unique())}
