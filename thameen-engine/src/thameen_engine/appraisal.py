"""What the ministry's RE-01 guide asks for, in one object the backend can call.

Service.appraise()      both values of a property (market and yearly rental) with factors, sources, date and confidence
Service.price_map()     average price per m2 of each zone and use
Service.price_trends()  how prices moved
Service.data_status()   what the figures rest on and when they were updated
Service.options()       lists for the form
"""
import datetime as dt
import functools
import json
import re
import threading

import h3
import numpy as np
import pandas as pd

from . import costs, income
from .config import (MIN_STATED, NEW_CITIES, ACTIVITIES, DATA_ROOT, DATABASE_URL, DEAL_NAMES, DEAL_TYPES, FINISHING, FURNISHED, H3_RES, LOGS, MIN_COMPARABLES, MODELS,
                     NEIGHBOUR_KM, TARGET_COVERAGE, USE_NAMES, USE_TYPES, VIEW)
from .data import LOCAL, _nearest, _query, km, places
from .engine import ADVERTISED_NOTE, HOTEL_CLASS_NOTE, Engine, InvalidProperty, _num, _text, old_district
from .messages import GOVERNORATES_EN, district_names
from .report import BASES, PARAMS

CONDITION = ("excellent", "good", "fair", "poor")
UTILITIES = ("electricity", "water", "sewage", "gas")
MIN_ZONE_ROWS = 5        # fewer real prices than this: the zone is left off the map
MAX_AGE_DAYS = 730       # published prices older than this are not used
MIN_MARGIN = 0.20        # team assumption: a single published average is shown with at least +/-20%
SIMILAR = 2.0            # a nearby city counts only if its land or housing prices are within this factor
MAX_SPREAD = 6           # published prices further apart than this say nothing useful about one property
RECENT_DAYS = 365
MAX_KNOWN_SALES = 10
RENT_FACTOR = 3.0        # an actual rent this many times above or below the market rent is not capitalised: old-law rents and slips of the keyboard (team choice)
ROOM_M2 = 10             # a hotel with less floor than this per room is a slip of the keyboard
LAND_PPM2 = (50, 1_000_000)  # an appraiser's entry outside this is a slip of the keyboard, such as thousands typed as millions
ALL_CITIES = "كل المدن"   # the row of price_trend.csv that covers every city

FIELDS = ("use_type", "governorate", "city", "district", "street", "compound", "lat", "lon", "view", "area_m2", "outdoor_area_m2", "subtype",
          "rooms", "star_rating", "bathrooms", "floor", "total_floors", "elevator", "year_built", "building_age", "structural_condition", "finishing",
          "furnished", "utilities", "features", "annual_rent", "assumptions", "known_sales")
# fields the models could learn from once there is data for them
MODEL_FIELDS = ("district", "compound", "view", "subtype", "rooms", "bathrooms", "floor", "building_age", "outdoor_area_m2", "finishing", "furnished")
ALWAYS_USED = {"use_type", "governorate", "city", "area_m2"}
# sign of each assumption's effect: value = rent x (1 - vacancy) x (1 - expenses) / cap rate
_EFFECT = {"cap_rate": lambda x: 1 / x, "vacancy": lambda x: 1 - x, "expense_ratio": lambda x: 1 - x, "adr": float, "occupancy": float}
_LOW = {"ar": "منخفض", "en": "Low"}
APPRAISER_SOURCE = "إدخال المقيّم (Appraiser's entry)"


def msg(ar, en):
    return {"ar": ar, "en": en}


@functools.lru_cache(maxsize=1)
def _domains():
    s = pd.read_csv(DATA_ROOT / "data/reference/sources.csv", encoding="utf-8-sig")
    return dict(zip(s.domain, s.name))


def _source_name(url):
    host = str(url).split("//")[-1].split("/")[0].removeprefix("www.")
    return next((n for d, n in _domains().items() if host == d or host.endswith("." + d)), host)


def _clean(v):
    """NaN and numpy types out, so the answer is always valid JSON."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v.item() if isinstance(v, np.generic) else v


def _stats(prices, k=1):
    p = np.asarray(prices, dtype=float) * k
    q = lambda x: round(float(np.quantile(p, x)))
    return {"count": len(p), "mean": round(float(p.mean())), "median": q(0.5), "min": round(float(p.min())), "max": round(float(p.max())), "p10": q(0.1), "p90": q(0.9)}


def _activities(text):
    """Activity classes named in a text: the plot's permitted use."""
    return {k for k, w in ACTIVITIES.items() if re.search(w, _text(text) or "")}


def _is_farm(s):
    """Farm land: every land price we hold is for building plots, so none of them says anything about it."""
    return s["use_type"] == "land" and bool(re.search("زراع|استصلاح|farm|agricult", (_text(s.get("subtype")) or "").lower()))


def _note_activity(note):
    """Published land prices that hold for one activity only start their note with "activity: ...;"."""
    m = re.match(r"activity: ([^;]+);", note) if isinstance(note, str) else None
    return _activities(m[1]) if m else None


class Service:
    def __init__(self, url=DATABASE_URL, models=MODELS):
        self.url, self._lock = url, threading.Lock()
        self.eng = Engine(url, models)
        self._read_status()

    def refresh(self):
        """Call after the daily data update."""
        self.eng.refresh()
        self._read_status()

    def _read_status(self):
        r = _query("SELECT finished_at, rows_total, rows_new FROM pipeline_runs WHERE finished_at IS NOT NULL ORDER BY finished_at DESC LIMIT 1", self.url)
        self.updated_at = pd.Timestamp(r.finished_at.iloc[0]).isoformat(timespec="seconds") if len(r) else None
        self.real = self.eng.rows[~self.eng.rows.is_synthetic]
        f = DATA_ROOT / "data/reference/price_trend.csv"
        self._trend = pd.read_csv(f, encoding="utf-8-sig") if f.exists() else None
        f = DATA_ROOT / "data/reference/market_supply.csv"
        self._supply = pd.read_csv(f, encoding="utf-8-sig") if f.exists() else None
        self._levels = []
        for use in ("land", "residential"):
            g = self.real[(self.real.use_type == use) & (self.real.deal_type == "sale")].groupby("city").price_per_m2
            self._levels.append(g.median()[g.size() >= MIN_COMPARABLES].to_dict())
            if use == "land":
                self._land = g.median().to_dict()  # even one price: enough to refuse a neighbour that is far from it
        g = self.real[(self.real.use_type == "residential") & (self.real.deal_type == "sale")].groupby("city").price_per_m2
        self._top_home = float(g.median()[g.size() >= 30].max())  # the dearest city we can measure
        self._land_factor = _within_city_factor(self.real[(self.real.use_type == "land") & (self.real.deal_type == "sale")])

    # ---------------------------------------------------------------- input

    def _property(self, prop, now):
        if not isinstance(prop, dict):
            raise InvalidProperty("the property must be an object")
        unknown = sorted(set(prop) - set(FIELDS))
        if unknown:
            raise InvalidProperty(f"unknown fields: {', '.join(map(str, unknown))}")
        p = {k: v for k, v in prop.items() if v is not None and v != "" and v != []}
        for k in ("street", "features", "district", "compound", "subtype", "governorate"):
            if k in p and not isinstance(p[k], str):
                raise InvalidProperty(f"{k} must be text")
        if ("lat" in p) != ("lon" in p):
            raise InvalidProperty("lat and lon go together")
        if "elevator" in p and not isinstance(p["elevator"], bool):
            raise InvalidProperty("elevator must be true or false")
        if p.get("structural_condition") not in (None, *CONDITION):
            raise InvalidProperty(f"structural_condition must be one of {', '.join(CONDITION)}")
        if "utilities" in p and (not isinstance(p["utilities"], list) or not set(p["utilities"]) <= set(UTILITIES)):
            raise InvalidProperty(f"utilities must be a list of {', '.join(UTILITIES)}")
        _num(p, "outdoor_area_m2", 0, 5e7), _num(p, "total_floors", 0, 200)
        if "annual_rent" in p:
            p["annual_rent"] = _num(p, "annual_rent", 0)  # typed as text it must still count as a number
        if not isinstance(p.get("assumptions", {}), dict):
            raise InvalidProperty("assumptions must be an object")
        if "known_sales" in p:
            p["known_sales"] = _known_sales(p["known_sales"], p.get("use_type"), now)
        if _num(p, "floor") is not None and _num(p, "total_floors") and _num(p, "floor") > _num(p, "total_floors"):
            raise InvalidProperty("floor is above total_floors", "الدور المكتوب أعلى من عدد أدوار المبنى")
        if p.get("use_type") == "hotel" and _num(p, "rooms") and _num(p, "area_m2") and _num(p, "area_m2") / _num(p, "rooms") < ROOM_M2:
            raise InvalidProperty(f"the hotel has less than {ROOM_M2} m2 per room: check the area and the rooms", f"مساحة الفندق أقل من {ROOM_M2} متر لكل غرفة. راجع المساحة وعدد الغرف")
        year = _num(p, "year_built", 1800, now.year)
        if year is not None:
            p["building_age"] = now.year - year
        s = self.eng._subject(p)
        gov = p.get("governorate")
        if gov and s["governorate"] and places_equal(gov, s["governorate"]) is False:
            raise InvalidProperty(f"{s['city']} is in {s['governorate']}, not {gov}")
        return p, s

    def _location(self, s):
        out = {"governorate": s["governorate"], "city": s["city"], "lat": s["lat"], "lon": s["lon"],
               "precision": "exact" if s["exact_location"] else "city_centre", "nearest_km": {}}
        if s["exact_location"]:
            at = np.array([s["lat"]]), np.array([s["lon"]])
            out["nearest_km"] = {c: round(float(_nearest(c, *at)[0]), 2) for c in LOCAL}
        return out

    # ---------------------------------------------------------------- one value

    def _similar(self, a, b, use):
        """The guide widens the search to nearby areas with similar characteristics: compare price levels, land first. None: not known.

        Land is compared with land only: flats cost about the same in Zamalek and New Cairo, and the ground under them does not.
        """
        for level in [self._land] if use == "land" else self._levels:
            if a in level and b in level:
                return 1 / SIMILAR <= level[a] / level[b] <= SIMILAR
        return None

    def _published(self, s, deal, now, known=()):
        """Published prices of this use: same city first, then cities within NEIGHBOUR_KM. Prices as published (rent is monthly)."""
        r = self.eng.ranges
        r = r[(r.use_type == s["use_type"]) & (r.deal_type == deal) & r.ppm2_min.notna() & r.ppm2_max.notna()]  # "highest price only" notices left out
        a = pd.DataFrame({"city": r.city, "low": r.ppm2_min, "high": r.ppm2_max, "price_basis": r.price_basis, "date": pd.to_datetime(r.date), "source_url": r.source_url, "note": r.note, "area_min": r.area_min, "area_max": r.area_max})
        d = self.real[(self.real.use_type == s["use_type"]) & (self.real.deal_type == deal)]
        if len(d) > 50:  # types with many rows go through the model; its published averages and this city's own completed land sales are the fallback
            d = d[(d.price_basis == "realized") & (d.city == s["city"])] if s["use_type"] == "land" else d.iloc[:0]
        b = pd.DataFrame({"city": d.city, "low": d.price_per_m2, "high": d.price_per_m2, "price_basis": d.price_basis, "date": d.listing_date, "source_url": d.source_url,
                          "note": [", ".join(filter(None, (_text(x.district) or x.city, _text(x.subtype) if s["use_type"] == "land" else None, f"{x.area_m2:,.0f} m2"))) for x in d.itertuples()]})
        t = pd.concat([x for x in (a, b) if len(x)], ignore_index=True) if len(a) or len(b) else a
        t = t[(t.date <= now) & ((now - t.date).dt.days <= MAX_AGE_DAYS)]
        if s["use_type"] == "land" and len(t):
            mine, of = _activities(s.get("subtype")), t.note.map(_note_activity)
            # an industrial tariff or a sports-club fee says nothing about other plots, and other plots say nothing about factory land
            t = t[of.map(lambda x: x == mine if x else mine != {"industrial"}).astype(bool)]
        if _is_farm(s):
            t = t.iloc[:0]
        same = t[t.city == s["city"]]
        if known and deal == "sale":
            k = pd.DataFrame([{"city": s["city"], "low": x["price_per_m2"], "high": x["price_per_m2"], "price_basis": "appraiser", "date": pd.Timestamp(x["date"]), "source_url": None,
                               "note": f"{x['area_m2']:,.0f} m2"} for x in known])
            held = same[(same.price_basis == "realized") & ~same.low.map(lambda v: bool((abs(k.low / v - 1) < 0.005).any())).astype(bool)]  # the appraiser may enter an auction we already hold
            return pd.concat([x for x in (k, held) if len(x)], ignore_index=True), "area"
        if s["use_type"] == "land" and (same.price_basis == "realized").any():
            same = same[same.price_basis == "realized"]  # decision 191: a completed sale is better evidence than an offer or an average
        if len(same):
            return same, "area"
        c = places().coords
        here = c.get(s["city"])
        if here is None or not len(t):
            return t.iloc[:0], "none"
        dist = t.city.map(lambda x: float(km(*here, *c[x])) if x in c else np.inf)
        top = self.eng.ranges[(self.eng.ranges.city == s["city"]) & (self.eng.ranges.use_type == s["use_type"]) & (self.eng.ranges.deal_type == deal)].ppm2_max.max()
        near = t[(dist <= NEIGHBOUR_KM) & t.city.map(lambda x: self._similar(s["city"], x, s["use_type"]) is True).astype(bool)]
        if len(near) and top < ((near.low + near.high) / 2).median():
            return t.iloc[:0], "none"  # the nearby cities sell above the highest price published in this city
        return near, "neighbours" if len(near) else "none"

    def _from_published(self, out, s, deal, now, known=()):
        t, level = self._published(s, deal, now, known)
        if not len(t):
            return None
        if level == "area" and t.high.max() / t.low.min() > MAX_SPREAD and (t.low == t.high).any():
            avg = t[(t.price_basis == "market_avg") & (t.low == t.high)]
            t = avg if len(avg) else t  # averages describe the market better than single offers far from each other
        sized = False
        if s["use_type"] != "land" and t.high.max() / t.low.min() > SIMILAR and t.area_min.notna().all() and t.area_max.notna().all():
            fits = t[(t.area_min <= s["area_m2"] * SIMILAR) & (t.area_max >= s["area_m2"] / SIMILAR)]  # small and large units sell at very different prices per m2
            if 0 < len(fits) < len(t):
                t, sized = fits, True
        low, high, mid = t.low.min(), t.high.max(), float(((t.low + t.high) / 2).median())
        if high / low > MAX_SPREAD:
            out["reasons"].append(msg(f"الأسعار المتاحة متباعدة جدًا ({low:,.0f} إلى {high:,.0f} جنيه للمتر)، فما تنفعش لتقدير عقار واحد.",
                                      f"The prices at hand are too far apart (EGP {low:,.0f} to {high:,.0f} per m2) to value one property."))
            return None
        sold = s["use_type"] == "land" and level == "area" and bool(t.price_basis.isin(("realized", "appraiser")).all())
        f, entered = self._land_factor if sold else None, int((t.price_basis == "appraiser").sum())
        low, high = (min(low, mid / f), max(high, mid * f)) if f else (min(low, mid * (1 - MIN_MARGIN)), max(high, mid * (1 + MIN_MARGIN)))
        where = ("نفس المدينة", "the same city") if level == "area" else ("مدن قريبة مستوى أسعارها مشابه", "nearby cities with similar price levels")
        why = [msg(f"مبني على {len(t)} سعر أو متوسط منشور من {where[0]}، مش على موديل", f"Based on {len(t)} published prices or averages from {where[1]}, not on a model"),
               msg("ما اتعدلش حسب المساحة أو الدور أو التشطيب أو الإطلالة", "Not adjusted for size, floor, finishing or view"),
               msg(f"أقل هامش في النطاق {MIN_MARGIN:.0%}، وده افتراض من الفريق", f"The range is at least {MIN_MARGIN:.0%} either side, a team assumption")]
        if sold:
            n = len(t) - entered
            parts = [x for x in ((f"{entered} بيعة أدخلها المقيّم", f"{entered} sales entered by the appraiser") if entered else None, (f"{n} سعر مزاد فعلي في نفس المدينة", f"{n} completed auction prices in the same city") if n else None) if x]
            why[0] = msg(f"مبني على {' و'.join(x[0] for x in parts)}، مش على موديل", f"Based on {' and '.join(x[1] for x in parts)}, not on a model")
            if entered:
                why.append(msg("بيعات المقيّم اتحسبت زي ما اتكتبت، والنظام ما راجعهاش. لازم يكون معاها مستند يثبتها", "The appraiser's sales are used as typed and were not verified by the system. They need supporting documents"))
            if f:
                why[2] = msg(f"النطاق واسع (من القيمة ÷ {f:.1f} إلى القيمة × {f:.1f})، لأن ده اللي بيغطي {TARGET_COVERAGE:.0%} من فروق أسعار الأراضي جوه المدينة الواحدة في بياناتنا",
                             f"The range is wide (the value ÷ {f:.1f} to the value × {f:.1f}) because that covers {TARGET_COVERAGE:.0%} of the differences between land prices within one city in our data")
            if t.note.str.contains("ومبان").any():
                why.append(msg("سعر المزاد شامل مباني قايمة على الأرض، مش أرض فاضية", "The auction price includes buildings standing on the plot, not bare land"))
        if sized:
            why.append(msg("استخدمنا أسعار الوحدات القريبة من مساحة العقار بس، لأن أسعار المتر في المدينة بتفرق جدًا بين الوحدات الصغيرة والكبيرة",
                           "Only prices of units close to this size were used, because prices per m2 in the city differ widely between small and large units"))
        if t.price_basis.eq("gov_offer").all():
            why.append(msg("ده سعر طرح حكومي محدد من الجهة، مش بيعة تمت ولا سعر سوق", "This is an official offer price set by the authority, not a completed sale or a market price"))
        if t.note.str.contains("instalments").any():
            why.append(msg("فيه متوسطات من إعلانات تقسيط ما اتحولتش لسعر كاش، فالقيمة ممكن تكون أعلى من الكاش",
                           "Some averages come from instalment adverts not converted to cash, so the value may be above a cash price"))
        spread = [round(100 * (low / mid - 1), 1), round(100 * (high / mid - 1), 1)]
        a = s["area_m2"] * (12 if deal == "rent" else 1)  # published rents are stored per month
        return {"method": "published_prices", "data_basis": "appraiser_sales" if entered else "published_averages", "value_low": low * a, "value_mid": mid * a, "value_high": high * a,
                "top_factors": [{"name": msg("أسعار البيع الفعلية في المنطقة", "Completed sale prices in the area") if sold else msg("أسعار المتر المنشورة في المنطقة", "Published prices per m² in the area"), "effect_pct": None, "range_pct": spread}],
                "comparables_level": level, "confidence": {"level": "low", "label": _LOW, "reasons": why}, "data_as_of": str(t.date.max().date()), "_rows": t}

    def _income_assumptions(self, s, overrides):
        try:
            a = income.assumptions(s["use_type"], s["governorate"], overrides, s["furnished"], s["city"], s["star_rating"])
        except (ValueError, TypeError) as e:
            raise InvalidProperty(str(e)) from None
        return a

    def _derive(self, out, s, deal, other, overrides):
        """The missing value from the other one through the capitalisation rate."""
        a = self._income_assumptions(s, overrides)
        if not a:
            return None
        published_use = s["use_type"] == "land" and pd.Series([_text(s["subtype"]) or ""]).str.contains(ACTIVITIES["industrial"]).iloc[0]
        if s["use_type"] in ("hotel", "land"):  # a hotel is leased as a whole to an operator; a plot has no vacancy or running costs in the rule
            a = {"cap_rate": a["cap_rate"]}
            if s["use_type"] == "land" and not published_use and a["cap_rate"]["status"] == "published":
                a["cap_rate"] = {**a["cap_rate"], "status": "assumption"}  # the rule was published for industrial land
        else:
            a = {k: a[k] for k in ("cap_rate", "vacancy", "expense_ratio")}
        factor = lambda k: a["cap_rate"][k] / ((1 - a["vacancy"][k]) * (1 - a["expense_ratio"][k]) if "vacancy" in a else 1)
        f = {k: factor(k) for k in ("low", "mid", "high")}
        if deal == "rent":
            v = {k: other[f"value_{k}"] * f[k] for k in f}
        else:
            v = {"low": other["value_low"] / f["high"], "mid": other["value_mid"] / f["mid"], "high": other["value_high"] / f["low"]}
        if deal == "sale" and s["use_type"] in ("office", "commercial") and a["cap_rate"]["status"] != "appraiser":
            # The published yields describe Grade A buildings. On ordinary rents they can give a price below homes in the same city.
            home = self._levels[1].get(s["city"])
            if home is None or v["mid"] / s["area_m2"] < home:
                out["reasons"].append(msg("مفيش أسعار بيع منشورة هنا، والحساب من الإيجار بيطلّع سعر أقل من السكني في نفس المدينة أو ما نقدرش نراجعه، فما عرضناهوش. المقيّم يقدر يدخل معدل عائد مناسب.",
                                          "No published sale prices here, and deriving one from rent gives less than homes in the same city or cannot be checked, so it is not shown. The appraiser can enter a suitable yield."))
                return None
        if deal == "sale" and s["use_type"] == "residential" and a["cap_rate"]["status"] != "appraiser" and v["mid"] / s["area_m2"] > self._top_home:
            out["reasons"].append(msg("مفيش أسعار بيع كفاية هنا، والحساب من الإيجار بيطلّع سعر متر أعلى من أغلى مدينة عندنا، فغالبًا الإيجارات المعلنة مفروش أو سياحي، وما عرضناش الرقم. المقيّم يقدر يدخل معدل عائد مناسب.",
                                      "Not enough sale prices here, and deriving one from rent gives more per m2 than the dearest city we hold, so the advertised rents are probably furnished or short lets and the figure is not shown. The appraiser can enter a suitable yield."))
            return None
        src = ("القيمة السوقية", "the market value") if deal == "rent" else ("القيمة الإيجارية", "the rental value")
        why = [msg(f"مفيش أسعار مباشرة، فالقيمة محسوبة من {src[0]} بمعدل العائد", f"No direct prices, so this is derived from {src[1]} through the yield")]
        if s["use_type"] == "hotel":
            why.append(msg("محسوبة كإيجار الفندق كله، ومن غير خصم ربح المشغّل، فهي أقرب للحد الأعلى", "Rent of the whole hotel before any operator's profit, so closer to an upper limit"))
            why += [x for x in other["confidence"]["reasons"] if x in (HOTEL_CLASS_NOTE, ADVERTISED_NOTE)]
        if s["use_type"] == "land" and a["cap_rate"]["status"] != "appraiser":
            why.append(msg("الإيجار السنوي الأول 5% من سعر الأرض، حسب قاعدة هيئة التنمية الصناعية المنشورة (ديسمبر 2026)، وبيزيد 10% كل سنة",
                           "First-year rent is 5% of the land price, the Industrial Development Authority's published rule (December 2026), rising 10% a year"))
            if not published_use:
                why.append(msg("القاعدة منشورة للأراضي الصناعية بس، وتطبيقها على النشاط ده افتراض من الفريق",
                               "The rule was published for industrial land only; applying it to this activity is a team assumption"))
        if any(x["status"] == "assumption" for x in a.values()):
            why.append(msg("بعض الأرقام افتراضات من الفريق، ويجب أن يراجعها المقيّم.", "Some figures are team assumptions the appraiser must review."))
        return {"method": "yield", "data_basis": "published_assumptions", **{f"value_{k}": x for k, x in v.items()}, "assumptions": a,
                "top_factors": [{"name": msg(*DEAL_NAMES_YEAR["sale" if deal == "rent" else "rent"]), "effect_pct": None, "range_pct": None},
                                *(other["top_factors"][:4] if s["use_type"] == "land" else _sensitivity(a, invert=deal == "rent"))],
                "confidence": {"level": "low", "label": _LOW, "reasons": why}, "data_as_of": other["data_as_of"], "_rows": None}

    def _value(self, p, s, deal, now, allow_synthetic):
        """Direct evidence for one value: the model, then income, then published prices."""
        base = self.eng.valuate({k: v for k, v in p.items() if k not in ("annual_rent", "assumptions", "known_sales")} | (
            {k: p[k] for k in ("annual_rent", "assumptions") if k in p} if deal == "sale" else {}) | {"deal_type": deal}, as_of=now, allow_synthetic=allow_synthetic)
        if _is_farm(s):
            base = {**base, "status": "insufficient_data", "method": None, "data_basis": None, "confidence": None, "price_per_m2": None, "top_factors": [], "comparables": [], "comparables_level": None,
                    "data_as_of": None, "value_low": None, "value_mid": None, "value_high": None,
                    "reasons": [msg("كل أسعار الأراضي عندنا لأراضي مباني، ومفيش ولا سعر أرض زراعية، فما ينفعش نقيس عليها. المقيّم يقدر يدخل بيعات يعرفها.",
                                    "All our land prices are for building plots and none is for farm land, so they cannot be used. The appraiser can enter known sales.")]}
        if base["method"] == "hedonic_model" and s["use_type"] == "land" and _activities(s["subtype"]) == {"industrial"}:
            base = {**base, "status": "insufficient_data", "method": None, "data_basis": None, "confidence": None, "price_per_m2": None, "top_factors": [], "comparables": [], "comparables_level": None,
                    "data_as_of": None, "value_low": None, "value_mid": None, "value_high": None,
                    "reasons": [msg("أسعار الأراضي عند الموديل تجارية وسكنية وخدمية، ومفيهاش أراضي مصانع، فما استخدمناهوش.", "The model's land prices are commercial, residential and service plots, with no factory land, so it was not used.")]}
        if base["method"] == "hedonic_model" and s["use_type"] in ("office", "commercial", "industrial") and base["comparables_level"] == "neighbours":
            # Too few adverts in the city itself, and the model does not check that the nearby cities are alike: use published prices, which do.
            base = {**base, "status": "insufficient_data", "method": None, "data_basis": None, "confidence": None, "price_per_m2": None, "top_factors": [], "comparables": [], "comparables_level": None,
                    "data_as_of": None, "value_low": None, "value_mid": None, "value_high": None,
                    "reasons": [msg(f"أقل من {MIN_COMPARABLES} إعلانات من النوع ده في المدينة نفسها، فما استخدمناش الموديل.", f"Fewer than {MIN_COMPARABLES} adverts of this type in the city itself, so the model was not used.")]}
        if base["method"] == "hedonic_model" and s["use_type"] == "land" and deal == "sale" and base["comparables_level"] == "neighbours" and (self._published(s, deal, now)[0].price_basis == "realized").any():
            # decision 191: a completed sale in the city itself is better evidence than offers in the cities around it
            base = {**base, "status": "insufficient_data", "method": None, "data_basis": None, "confidence": None, "price_per_m2": None, "top_factors": [], "comparables": [], "comparables_level": None,
                    "data_as_of": None, "value_low": None, "value_mid": None, "value_high": None,
                    "reasons": [msg("فيه بيعة فعلية في المدينة نفسها، وهي دليل أقوى من عروض المدن القريبة (قرار 191).", "There is a completed sale in the city itself, which is better evidence than offers in nearby cities (decision 191).")]}
        if base["method"] == "hedonic_model" and s["use_type"] == "residential" and deal == "rent" and base["comparables_level"] == "neighbours" and base["data_basis"] == "real":
            # rents of nearby cities were 1.9 times the real ones where we could check, rent from the city's own sale value 1.3 times (January 2027, README)
            base = {**base, "status": "insufficient_data", "method": None, "data_basis": None, "confidence": None, "price_per_m2": None, "top_factors": [], "comparables": [], "comparables_level": None,
                    "data_as_of": None, "value_low": None, "value_mid": None, "value_high": None,
                    "reasons": [msg(f"أقل من {MIN_COMPARABLES} إيجارات مناسبة في المدينة نفسها، وإيجارات المدن القريبة ممكن تكون أعلى بكتير، فما استخدمناهاش.",
                                    f"Fewer than {MIN_COMPARABLES} suitable rents in the city itself, and rents in nearby cities can be far higher, so they were not used.")]}
        if base["method"] == "hedonic_model" and s["use_type"] in ("residential", "land") and base["comparables_level"] == "neighbours" and base["data_basis"] == "real":
            alike = {c: self._similar(s["city"], c, s["use_type"]) for c in {x["city"] for x in base["comparables"]} - {s["city"]}}
            far, open_ = [c for c, x in alike.items() if x is False], [c for c, x in alike.items() if x is None]
            gov = places().governorate
            if s["use_type"] == "residential" and open_ and not far and s["city"] not in NEW_CITIES and "الجديدة" not in s["city"] and s["governorate"] not in {gov.get(x["city"]) for x in base["comparables"]}:
                far, why = open_, ("كل الأسعار القريبة من محافظة تانية، ومفيش دليل إنها مشابهة", "every nearby price is from another governorate, with nothing to show that they are alike")
            elif s["use_type"] == "land" and open_:
                far, why = open_, ("مفيش أسعار أراضي في المدينة نفسها نتأكد بيها إن أقرب المدن مشابهة", "there are no land prices in the city itself to confirm that the nearest cities are alike")
            else:
                why = ("مستوى الأسعار في أقرب المدن بعيد عنها", "price levels in the nearest cities are far from it")
            if far:
                base = {**base, "status": "insufficient_data", "method": None, "data_basis": None, "confidence": None, "price_per_m2": None, "top_factors": [], "comparables": [], "comparables_level": None,
                        "data_as_of": None, "value_low": None, "value_mid": None, "value_high": None,
                        "reasons": [msg(f"أقل من {MIN_COMPARABLES} أسعار من النوع ده في المدينة نفسها، و{why[0]} ({'، '.join(sorted(far))})، فما استخدمناش الموديل.",
                                        f"Fewer than {MIN_COMPARABLES} prices of this type in the city itself, and {why[1]} ({', '.join(sorted(far))}), so the model was not used.")]}
            elif open_:
                base["confidence"]["reasons"].append(msg(f"حالات المثل من مدن قريبة، ومفيش أسعار كفاية نتأكد بيها إنها مشابهة: {'، '.join(sorted(open_))}",
                                                         f"The comparables come from nearby cities, and there are not enough prices to confirm they are alike: {', '.join(sorted(open_))}"))
            if base["status"] == "ok" and s["use_type"] == "residential" and deal == "sale" and old_district(s):
                base["confidence"]["reasons"].append(msg("في أحياء القاهرة الكبرى القديمة اللي أسعارها قليلة، لما خبّينا أسعار معلنة وقدّرناها، نص التقديرات طلعت أعلى من السعر المعلن بأكتر من 20%. المقيّم يراجع بأسعار من الحي نفسه",
                                                         "In older districts of Greater Cairo with few prices, half of our estimates of adverts we had hidden came out more than 20% above the advertised price. The appraiser should check against prices from the district itself"))
        k = 12 if deal == "rent" else 1  # the model prices a month; the guide defines rental value per year
        out = {"status": base["status"], "kind": "rental_value" if deal == "rent" else "market_value", "currency": "EGP", "period": "year" if deal == "rent" else None}
        out |= {f"value_{x}": None if base[f"value_{x}"] is None else base[f"value_{x}"] * k for x in ("low", "mid", "high")}
        out |= {"price_per_m2": None, "monthly": None, "confidence": base["confidence"], "method": base["method"], "data_basis": base["data_basis"],
                "data_as_of": base["data_as_of"], "top_factors": [{**f, "range_pct": None} for f in base["top_factors"]],
                "comparables": [{**c, "price_per_m2": c["price_per_m2"] * k, "adjusted_price_per_m2": c["adjusted_price_per_m2"] and c["adjusted_price_per_m2"] * k} for c in base["comparables"]], "comparables_level": base["comparables_level"],
                "comparables_summary": None, "area_prices": None, "assumptions": base["assumptions"], "reasons": list(base["reasons"]), "published_prices": [], "data_sources": [], "inputs_not_used": []}
        rows = None
        if base["status"] == "ok" and base["method"] == "income":
            out["top_factors"] = [{"name": msg("إيرادات الغرف", "Room revenue") if not p.get("annual_rent") else msg("الإيجار السنوي الفعلي", "Actual yearly rent"), "effect_pct": None, "range_pct": None},
                                  *_sensitivity(base["assumptions"])]
            out["data_as_of"] = str(now.date())
        elif base["status"] != "ok":
            got = self._from_published(out, s, deal, now, p.get("known_sales", ()))
            if got:
                rows = got.pop("_rows")
                out |= {**got, "status": "ok"}
                if not out["comparables"]:
                    out["comparables_level"] = got["comparables_level"]
        if out["method"] == "hedonic_model" and deal == "sale" and p.get("known_sales"):
            m = float(np.median([x["price_per_m2"] for x in p["known_sales"]]))
            diff = 100 * (m * s["area_m2"] / out["value_mid"] - 1)
            out["confidence"]["reasons"].append(msg(f"بيعات المقيّم (وسيطها {m:,.0f} جنيه للمتر) بتفرق {diff:+.0f}% عن التقدير. اتعرضت للمراجعة وما غيرتش الرقم، لأن المدينة فيها أسعار كفاية للموديل",
                                                    f"The appraiser's sales (median EGP {m:,.0f} per m2) differ by {diff:+.0f}% from the estimate. They are shown for review and did not change the figure, because the city has enough prices for the model"))
        if out["method"] == "hedonic_model" and deal == "sale" and s["use_type"] in ("office", "commercial"):
            out["confidence"]["reasons"] += self._auction_check(s, out["value_mid"] / s["area_m2"], now)
        return self._finish(out, base, rows, p, s, deal, now, k)

    def _auction_check(self, s, ppm2, now):
        """The model learns from asking prices. Say so when completed auctions in the same city ended outside its estimate; the figure is not changed."""
        r = self.eng.ranges
        when = pd.to_datetime(r.date)
        r = r[(r.use_type == s["use_type"]) & (r.deal_type == "sale") & (r.city == s["city"]) & (r.price_basis == "realized") & (when <= now) & ((now - when).dt.days <= MAX_AGE_DAYS)]
        if not len(r):
            return []
        low, high = r.ppm2_min.min(), r.ppm2_max.max()
        if ppm2 > high:
            return [msg(f"أعلى سعر في المزادات الفعلية المنشورة في المدينة {high:,.0f} جنيه للمتر، والتقدير أعلى منه. الموديل متعلم من أسعار إعلانات، فراجع الرقم",
                        f"The highest price in the published completed auctions of this city is EGP {high:,.0f} per m2, and the estimate is above it. The model learns from asking prices, so review the figure")]
        if ppm2 < low:
            return [msg(f"أقل سعر في المزادات الفعلية المنشورة في المدينة {low:,.0f} جنيه للمتر، والتقدير أقل منه، فراجع الرقم",
                        f"The lowest price in the published completed auctions of this city is EGP {low:,.0f} per m2, and the estimate is below it, so review the figure")]
        return []

    def _finish(self, out, base, rows, p, s, deal, now, k):
        for x in ("low", "mid", "high"):
            if out[f"value_{x}"] is not None:
                out[f"value_{x}"] = round(out[f"value_{x}"])
        if out["value_mid"] is not None:
            out["price_per_m2"] = round(out["value_mid"] / s["area_m2"])
            if deal == "rent":
                out["monthly"] = {f"value_{x}": round(out[f"value_{x}"] / 12) for x in ("low", "mid", "high")}
        if out["comparables"]:
            out["comparables_summary"] = _stats([c["price_per_m2"] for c in out["comparables"]])
        if out["data_basis"] == "real":
            out["area_prices"] = self._area_prices(s, deal, now, k)
        t = rows if rows is not None else self._published(s, deal, now)[0]
        t = t.sort_values("date", ascending=False)
        out["published_prices"] = [{"city": r.city, "price_per_m2_min": round(r.low * k), "price_per_m2_max": round(r.high * k), "price_basis": r.price_basis,
                                    "date": str(r.date.date()), "source": _source_name(r.source_url) if r.source_url else APPRAISER_SOURCE, "source_url": r.source_url, "note": _text(r.note)} for r in t.itertuples()][:8]
        out["data_sources"] = self._sources(out, s, deal)
        out["inputs_not_used"] = self._not_used(out, p, s, f"{s['use_type']}_{deal}")
        out["price_trend"] = self._price_trend(s["use_type"], deal, s["city"])
        return out

    def _area_prices(self, s, deal, now, k):
        """Average and range over the narrowest place with enough recent prices."""
        d = self.real[(self.real.use_type == s["use_type"]) & (self.real.deal_type == deal) & (self.real.city == s["city"]) & (self.real.listing_date <= now)]
        if not len(d):
            return None
        d = d[d.listing_date >= d.listing_date.max() - pd.Timedelta(days=RECENT_DAYS)]
        for scope in ("compound", "district", "city"):
            if scope != "city" and not s[scope]:
                continue
            m = d if scope == "city" else d[d[scope].astype(object).astype(str).str.casefold() == s[scope].casefold().strip()]
            if len(m) >= MIN_ZONE_ROWS:
                return {"scope": scope, "name": s[scope], **_stats(m.price_per_m2, k), "from": str(m.listing_date.min().date()), "to": str(m.listing_date.max().date())}
        return None

    def _price_trend(self, use_type, deal, city):
        """Change since December 2023 in compounds advertised in both periods: the city if it has enough of them, else every city together."""
        t = self._trend
        if t is None or use_type != "residential":
            return None
        t = t[t.deal_type == deal]
        rows = t[t.city == city] if len(t[t.city == city]) else t[t.city == ALL_CITIES]
        if not len(rows):
            return None
        r = rows.iloc[0]
        pct = lambda x: round(100 * float(x), 1)
        return {"scope": "all_cities" if r.city == ALL_CITIES else "city", "city": None if r.city == ALL_CITIES else r.city, "from": str(r.period_from), "to": str(r.period_to), "change_pct": pct(r.change_median),
                "typical_range_pct": [pct(r.change_q25), pct(r.change_q75)], "groups": int(r.groups), "source_url": r.source_url,
                "note": msg("تغير أسعار الإعلانات لنفس الكمبوند ونفس نوع الوحدة، دون خصم التضخم. مؤشر للسوق فقط، ولم يدخل في حساب القيمة. إعلانات البيع في 2023 لم تذكر نظام السداد.",
                            "Change in advertised prices for the same compound and unit type, not adjusted for inflation. A market indicator only, not used in the value. Sale adverts of 2023 did not state payment terms.")}

    def _market_indicators(self, s):
        """Published supply and demand figures of this use. Shown to the appraiser, never used in the value."""
        t = self._supply
        if t is None or s["governorate"] not in income.GREATER_CAIRO:  # the reports cover Greater Cairo only
            return []
        return [{"name": msg(r.name_ar, r.name_en), "value": r.value, "unit": r.unit, "period": str(r.period), "area": msg("القاهرة الكبرى" if r.area == "cairo" else r.area, "Greater Cairo" if r.area == "cairo" else r.area_en),
                 "source": _source_name(r.source_url), "source_url": r.source_url} for r in t[t.use_type == s["use_type"]].itertuples() if r.area in ("cairo", s["city"])]

    def _sources(self, out, s, deal):
        found = []
        if out["data_basis"] == "real":
            d = self.real[(self.real.use_type == s["use_type"]) & (self.real.deal_type == deal)]
            page = d.source_url.str.split("#").str[0]
            many = page.groupby([d.source, d.price_basis]).transform("nunique") > 3  # a news site: name the site, each comparable carries its own page
            link = page.where(~many, "https://" + page.str.split("/").str[2])
            for (name, basis, url), g in d.groupby([d.source, d.price_basis, link]):
                found.append({"name": name, "url": url, "price_basis": basis, "records": len(g), "latest_date": str(g.listing_date.max().date())})
        elif out["method"] == "published_prices":
            seen = {}
            for r in out["published_prices"]:
                x = seen.setdefault(r["source_url"], {"name": r["source"], "url": r["source_url"], "price_basis": r["price_basis"], "records": 0, "latest_date": r["date"]})
                x["records"] += 1
            found = list(seen.values())
        for a in {x["source_url"]: x for x in out["assumptions"].values() if x["source_url"]}.values():
            found.append({"name": _source_name(a["source_url"]), "url": a["source_url"], "price_basis": "assumption", "records": 1, "latest_date": None})
        return sorted(found, key=lambda x: -x["records"])[:10]

    def _not_used(self, out, p, s, key):
        """Fields the user filled in that did not move the figure. Said openly instead of implying they counted."""
        if out["status"] != "ok":
            return []
        used = set(ALWAYS_USED) | ({"lat", "lon"} if out["data_basis"] == "real" else set())
        if out["method"] == "hedonic_model" and key in self.eng.contexts:
            d = self.eng.contexts[key].df
            used |= {f for f in MODEL_FIELDS if f in d and d[f].notna().mean() > MIN_STATED}
            used |= {"year_built"} if "building_age" in used else set()
        elif out["method"] == "income":
            used |= {"annual_rent", "assumptions"} if p.get("annual_rent") else {"rooms", "assumptions", "star_rating"}
            used -= {"area_m2"}
        elif out["method"] == "yield":
            used |= {"assumptions"}
        elif out["data_basis"] == "appraiser_sales":
            used |= {"known_sales"}
        used -= {f for f in ("district", "compound", "subtype") if s.get(f) is None}  # a name we do not know
        return [f for f in FIELDS if f in p and f not in used and not (f == "building_age" and "year_built" in p)]

    # ---------------------------------------------------------------- approaches

    def _approaches(self, sale, rent, p, s, now, allow_synthetic):
        """The reconciliation table of the Egyptian standards (decision 191 of 2026): what each approach gives and how much the value rests on it.

        A second approach is a check. It is shown next to the value and never moves it.
        """
        def row(approach, role, v=None, income_=None, note=None):
            return {"approach": approach, "role": role, **{f"value_{k}": round(v[f"value_{k}"]) if v else None for k in ("low", "mid", "high")},
                    "difference_pct": None, "within_range": None, "income": income_, "note": note}
        cost = row("cost", "not_used", note=msg("لا توجد في النظام تكلفة بناء أو إهلاك موثقة لهذا النوع في هذه المدينة", "The system holds no sourced construction cost or depreciation for this type in this city"))
        direct = ("hedonic_model", "published_prices")
        a = None
        if s["use_type"] != "land":
            try:
                a = self._income_assumptions(s, p.get("assumptions"))
            except InvalidProperty:  # entries that belong to another use: they are listed in inputs_not_used
                a = self._income_assumptions(s, None)

        if rent["method"] == "yield":
            rents = [row("market", "not_used", note=msg("أسعار الإيجار لهذا النوع غير كافية", "Not enough rents of this type")),
                     row("income", "basis", rent, note=msg("مشتقة من القيمة السوقية بمعدل العائد", "Derived from the market value through the yield"))]
        else:
            ok = rent["status"] == "ok"
            rents = [row("market", "basis" if ok else "not_used", rent if ok else None, note=None if ok else msg("أسعار الإيجار لهذا النوع غير كافية", "Not enough rents of this type")),
                     row("income", "not_used", note=msg("القيمة الإيجارية مقدرة من إيجارات السوق مباشرة", "Rental value is read from market rents directly") if ok else msg("لا توجد قيمة سوقية يُشتق منها الإيجار", "There is no market value to derive a rent from"))]
        rent["approaches"] = [*rents, {**cost, "note": msg("تكلفة البناء لا تُستخدم لتقدير الإيجار في النظام", "The system does not use building cost to estimate rent")}]

        market = row("market", "not_used", note=msg("أسعار البيع لهذا النوع غير كافية", "Not enough sale prices of this type"))
        inc = row("income", "not_used", note=msg("لا يوجد إيجار مستقل للحساب منه", "There is no independent rent to work from"))
        if sale["method"] in direct:
            market = row("market", "basis", sale)
            if a and "vacancy" in a and rent["method"] in direct and "synthetic" not in (sale["data_basis"], rent["data_basis"]):
                v = {f"value_{k}": income.rented_value(rent[f"value_{k}"], a)[k] for k in ("low", "mid", "high")}
                inc = row("income", "check", v, income.statement(rent["value_mid"], a), msg("محسوبة من القيمة الإيجارية بعد الشواغر والمصروفات", "From the rental value, less vacancy and expenses"))
        elif sale["method"] in ("income", "yield"):
            used = sale["assumptions"]
            gross = rent["value_mid"] if sale["method"] == "yield" else p.get("annual_rent") or s["rooms"] * used["adr"]["mid"] * used["occupancy"]["mid"] * 365
            inc = row("income", "basis", sale, income.statement(gross, used))
            if p.get("annual_rent"):  # a let property: sale prices of similar ones are the check
                v = self._value({k: x for k, x in p.items() if k not in ("annual_rent", "assumptions")}, s, "sale", now, allow_synthetic)
                if v["status"] == "ok" and v["data_basis"] != "synthetic":
                    market = row("market", "check", v, note=msg("من أسعار البيع، دون الإيجار الفعلي", "From sale prices, without the actual rent"))
        for x in (market, inc):
            if x["role"] == "check":
                x["difference_pct"] = round(100 * (x["value_mid"] / sale["value_mid"] - 1), 1)
                x["within_range"] = sale["value_low"] <= x["value_mid"] <= sale["value_high"]
                if not x["within_range"]:
                    name = ("أسلوب الدخل", "income approach") if x["approach"] == "income" else ("أسلوب السوق", "market approach")
                    sale["confidence"]["reasons"].append(msg(f"{name[0]} يعطي قيمة مختلفة ({x['difference_pct']:+.0f}%) وهي خارج نطاق التقدير، ويجب أن يراجع المقيّم السبب: الأسعار نفسها أو معدل العائد المفترض",
                                                             f"The {name[1]} gives a different value ({x['difference_pct']:+.0f}%) outside the range of the estimate. The appraiser must find out why: the prices themselves or the assumed yield"))
        c = costs.new_building(s["use_type"], s["city"], s["area_m2"], p.get("building_age")) if sale["status"] == "ok" else None
        if c:  # land and building of a similar factory: a check for the appraiser, it moves neither the value nor the confidence
            cost = row("cost", "check", c, note=c["note"])
            cost["difference_pct"] = round(100 * (c["value_mid"] / sale["value_mid"] - 1), 1)
            cost["within_range"] = sale["value_low"] <= c["value_mid"] <= sale["value_high"]
            have = {x["url"] for x in sale["data_sources"]}
            sale["data_sources"] += [{"name": _source_name(u), "url": u, "price_basis": "assumption", "records": 1, "latest_date": None} for u in c["urls"] if u not in have]
        sale["approaches"] = [market, inc, cost]
        b = costs.building_only(s["use_type"], p.get("finishing"), s["area_m2"], p.get("building_age"), sale["value_mid"]) if sale["status"] == "ok" else None
        rent["building_cost"], sale["building_cost"] = None, b and {**b, **{k: round(b[k]) for k in ("value_low", "value_mid", "value_high")}}

    # ---------------------------------------------------------------- both values

    def appraise(self, prop, as_of=None, allow_synthetic=False):
        """Market value and yearly rental value of one property. Raises InvalidProperty on bad input (HTTP 422)."""
        now = pd.Timestamp(as_of or dt.date.today()).normalize()
        p, s = self._property(prop, now)
        rent, odd = self._value(p, s, "rent", now, allow_synthetic), None
        if p.get("annual_rent") and rent["method"] == "hedonic_model" and rent["data_basis"] == "real" and not 1 / RENT_FACTOR <= p["annual_rent"] / rent["value_mid"] <= RENT_FACTOR:
            self._income_assumptions(s, p.get("assumptions"))  # a wrong entry is refused even when the rent is set aside
            odd, p = p, {k: v for k, v in p.items() if k != "annual_rent"}
        sale = self._value(p, s, "sale", now, allow_synthetic)
        for x, other, deal in ((sale, rent, "sale"), (rent, sale, "rent")):
            if x["status"] != "ok" and other["status"] == "ok" and other["method"] != "yield" and other["data_basis"] != "synthetic":
                got = self._derive(x, s, deal, other, p.get("assumptions"))
                if got:
                    got.pop("_rows")
                    x |= {**got, "status": "ok"}
                    self._finish(x, None, None, p, s, deal, now, 12 if deal == "rent" else 1)
                    x["inputs_not_used"] = [f for f in other["inputs_not_used"] if f != "assumptions"]  # what moved the other value moved this one
                    have = {d["url"] for d in x["data_sources"]}
                    x["data_sources"] = [d for d in other["data_sources"] if d["url"] not in have] + x["data_sources"]  # it rests on the other value's data too
        for x, deal in ((sale, "sale"), (rent, "rent")):
            if x["status"] != "ok":
                if s["use_type"] == "hotel" and not s["rooms"]:
                    x["reasons"].append(msg("دخّل عدد غرف الفندق عشان نحسب القيمة من الدخل.", "Enter the number of hotel rooms to value it from income."))
            else:
                x["reasons"] = []
        self._approaches(sale, rent, p, s, now, allow_synthetic)
        if odd:
            p = odd
            sale["inputs_not_used"] = [*sale["inputs_not_used"], "annual_rent"]
            (sale["confidence"] or sale)["reasons"].insert(0, msg(f"الإيجار الفعلي المكتوب ({float(p['annual_rent']):,.0f} جنيه في السنة) بعيد جدًا عن إيجار السوق ({rent['value_mid']:,.0f})، فما استخدمناهوش في القيمة السوقية. لو إيجار قديم، لازم الخبير يقدّر تأثيره. ولو غلطة كتابة، صححها",
                                                                  f"The actual rent entered (EGP {float(p['annual_rent']):,.0f} a year) is very far from the market rent ({rent['value_mid']:,.0f}), so it was not used in the market value. For an old-law lease the appraiser must judge its effect; if it is a typing error, correct it"))
        ok = [x["status"] == "ok" for x in (sale, rent)]
        out = {"status": "ok" if all(ok) else "partial" if any(ok) else "insufficient_data",
               "property": {**{k: p.get(k) for k in FIELDS if k not in ("assumptions",)}, "governorate": s["governorate"], "city": s["city"], "compound": s["compound"], "furnished": s["furnished"]},
               "location": self._location(s), "market_value": sale, "rental_value": rent, "market_indicators": self._market_indicators(s), "model_version": self.eng.version, "data_updated_at": self.updated_at, "valued_at": str(now.date()),
               "disclaimer": msg("تقدير استرشادي يساعد المقيّم، والقرار النهائي للجنة.", "Indicative estimate to assist the appraiser. The final decision rests with the committee.")}
        out = _clean(out)
        self._audit(out)
        return out

    def _audit(self, r):
        keep = ("use_type", "city", "area_m2", "subtype", "rooms", "floor", "finishing", "view", "year_built", "structural_condition")
        line = {"at": dt.datetime.now().isoformat(timespec="seconds"), "input": {k: r["property"][k] for k in keep}, "status": r["status"], "model_version": r["model_version"],  # no street, notes or other free text
                **{k: {f: r[k][f] for f in ("status", "method", "data_basis", "value_low", "value_mid", "value_high", "data_as_of")} for k in ("market_value", "rental_value")}}
        line["input"]["subtype"] = line["input"]["subtype"] if line["input"]["subtype"] in self._subtypes() else None
        LOGS.mkdir(exist_ok=True)
        with self._lock, open(LOGS / "audit.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- map, trends, status, lists

    def price_map(self, use_type, deal_type="sale", level="district", city=None):
        """Zones with their average price per m2. Rent is per year. Price classes 1 (lowest) to 5 compare zones of the same use."""
        _choice("use_type", use_type, USE_TYPES), _choice("deal_type", deal_type, DEAL_TYPES), _choice("level", level, ("district", "city"))
        if city is not None:
            city = places().city(city) or _bad("city is not in cities.csv")
        k = 12 if deal_type == "rent" else 1
        d = self.real[(self.real.use_type == use_type) & (self.real.deal_type == deal_type)]
        if len(d):
            d = d[d.listing_date >= d.listing_date.max() - pd.Timedelta(days=RECENT_DAYS)]
        zones, keys = [], ["city", "district"] if level == "district" and use_type != "land" else ["city"]  # a land "district" is one plot
        for name, g in d.groupby(keys):
            if len(g) < MIN_ZONE_ROWS:
                continue
            exact = g[g.geocode_precision == "exact"]
            at = exact if len(exact) else g
            med = g.price_per_m2.median()
            zones.append({"zone_id": f"{use_type}:{deal_type}:{'|'.join(name)}", "governorate": g.governorate.iloc[0], "city": name[0], "district": name[1] if len(name) > 1 else None,
                          "use_type": use_type, "deal_type": deal_type, "data_basis": "real", **_stats(g.price_per_m2, k),
                          "dispersion_pct": round(100 * float((g.price_per_m2 - med).abs().mean() / med), 1),
                          "lat": at.lat.median(), "lon": at.lon.median(), "h3_cells": sorted(set(exact.h3.dropna())), "latest_date": str(g.listing_date.max().date()),
                          "price_basis": sorted(set(g.price_basis)), "source_urls": sorted(set(g.source_url.str.split("#").str[0]))[:5]})
        if not zones:  # no zone has enough prices: published averages of whole cities
            for c in sorted(set(self.eng.ranges.city) | set(d.city)):
                t, lvl = self._published({"use_type": use_type, "city": c}, deal_type, pd.Timestamp.today().normalize())
                if lvl != "area" or t.high.max() / t.low.min() > MAX_SPREAD:
                    continue
                at = places().coords.get(c, (None, None))
                zones.append({"zone_id": f"{use_type}:{deal_type}:{c}", "governorate": places().governorate.get(c), "city": c, "district": None, "use_type": use_type, "deal_type": deal_type,
                              "data_basis": "published_averages", "count": len(t), "mean": round(float(((t.low + t.high) / 2).mean()) * k), "median": round(float(((t.low + t.high) / 2).median()) * k),
                              "min": round(t.low.min() * k), "max": round(t.high.max() * k), "p10": None, "p90": None, "dispersion_pct": None, "lat": at[0], "lon": at[1], "h3_cells": [],
                              "latest_date": str(t.date.max().date()), "price_basis": sorted(set(t.price_basis)), "source_urls": sorted(set(t.source_url))})
        ranks = pd.Series([z["median"] for z in zones], dtype=float).rank(pct=True, method="average")
        for z, r in zip(zones, ranks):
            z["price_class"] = min(5, int(np.ceil(r * 5)))
        if city:
            zones = [z for z in zones if z["city"] == city]
        return _clean({"use_type": use_type, "deal_type": deal_type, "level": level if keys != ["city"] else "city", "currency": "EGP", "period": "year" if deal_type == "rent" else None,
                       "average": "median", "h3_resolution": H3_RES, "min_records": MIN_ZONE_ROWS, "data_updated_at": self.updated_at, "zones": sorted(zones, key=lambda z: -z["median"]),
                       "reasons": [] if zones else [msg("مفيش منطقة عندها بيانات كافية للنوع ده.", "No zone has enough data for this use.")]})

    def price_geojson(self, *a, **kw):
        """The same zones as GeoJSON: hexagons where locations are exact, otherwise a point at the city centre."""
        m = self.price_map(*a, **kw)
        features = []
        for z in m["zones"]:
            if z["h3_cells"]:
                geo = {"type": "MultiPolygon", "coordinates": [[_ring(c)] for c in z["h3_cells"]]}
            elif z["lat"] is not None:
                geo = {"type": "Point", "coordinates": [z["lon"], z["lat"]]}
            else:
                geo = None
            features.append({"type": "Feature", "id": z["zone_id"], "geometry": geo, "properties": {k: v for k, v in z.items() if k != "h3_cells"}})
        return {"type": "FeatureCollection", "features": features}

    def price_trends(self, use_type, deal_type="sale", city=None):
        """Median price per m2 of each month with enough prices."""
        _choice("use_type", use_type, USE_TYPES), _choice("deal_type", deal_type, DEAL_TYPES)
        if city is not None:
            city = places().city(city) or _bad("city is not in cities.csv")
        d = self.real[(self.real.use_type == use_type) & (self.real.deal_type == deal_type)]
        d = d[d.city == city] if city else d
        k, points = 12 if deal_type == "rent" else 1, []
        months = d.groupby(d.listing_date.dt.strftime("%Y-%m"))
        need = max(MIN_ZONE_ROWS, 0.1 * months.size().max()) if len(d) else 0  # a month with a handful of adverts says nothing next to one with thousands
        for month, g in months:
            if len(g) >= need:
                points.append({"month": month, "median": round(float(g.price_per_m2.median()) * k), "count": len(g)})
        return _clean({"use_type": use_type, "deal_type": deal_type, "city": city, "currency": "EGP", "period": "year" if deal_type == "rent" else None, "points": points,
                       "change_pct": round(100 * (points[-1]["median"] / points[0]["median"] - 1), 1) if len(points) > 1 else None,
                       "same_compounds": self._price_trend(use_type, deal_type, city),
                       "note": msg("التغير بين الشهور ممكن يكون سببه اختلاف العقارات المعروضة، مش الأسعار بس.", "Months can differ because different properties were on offer, not only because prices moved."),
                       "reasons": [] if len(points) > 1 else [msg("محتاجين شهرين على الأقل فيهم بيانات كافية.", "At least two months with enough data are needed.")]})

    def data_status(self):
        g = self.real.groupby(["use_type", "deal_type"])
        return _clean({"data_updated_at": self.updated_at, "model_version": self.eng.version,
                       "coverage": [{"use_type": u, "deal_type": d, "records": len(x), "cities": x.city.nunique(), "first_date": str(x.listing_date.min().date()), "latest_date": str(x.listing_date.max().date()),
                                     "price_basis": sorted(set(x.price_basis)), "has_model": f"{u}_{d}" in self.eng.contexts and self.eng.meta["models"][f"{u}_{d}"]["basis"] == "real"} for (u, d), x in g]})

    def _subtypes(self):
        return set(self.real[self.real.use_type == "residential"].subtype.dropna())

    def options(self, city=None):
        """Lists for the form. With a city: its districts and compounds."""
        if city is not None:
            c = places().city(city) or _bad("city is not in cities.csv")
            d = self.real[(self.real.city == c) & (self.real.use_type == "residential")]
            return {"city": c, "governorate": places().governorate.get(c), "districts": sorted(set(d.district.dropna())), "district_names_ar": {x: a for (y, x), a in district_names()[1].items() if y == c}, "compounds": self.eng.compounds.get(c, [])}
        names = lambda codes, ar: [{"code": x, "ar": a} for x, a in zip(codes, ar)]
        gov = {}
        for c, g in places().governorate.items():
            gov.setdefault(g, []).append(c)
        return {"use_type": [{"code": u, "ar": a, "en": e} for u, (a, e) in USE_NAMES.items()], "governorates": gov, "subtype_residential": sorted(self._subtypes()),
                "view": names(VIEW, ("شارع", "شارع رئيسي", "حديقة", "مياه")), "finishing": names(FINISHING, ("بدون تشطيب", "نصف تشطيب", "تشطيب كامل", "تشطيب فاخر")),
                "furnished": names(FURNISHED, ("غير مفروش", "مفروش جزئيًا", "مفروش")), "structural_condition": names(CONDITION, ("ممتازة", "جيدة", "متوسطة", "سيئة")),
                "utilities": names(UTILITIES, ("كهرباء", "مياه", "صرف صحي", "غاز")), "assumptions": [{"code": k, "ar": a, "en": e} for k, (a, e) in PARAMS.items()],
                "price_basis": [{"code": k, "ar": a, "en": e} for k, (a, e) in BASES.items()]}


DEAL_NAMES_YEAR = {"sale": DEAL_NAMES["sale"], "rent": ("القيمة الإيجارية السنوية", "Yearly rental value")}


def _known_sales(v, use_type, now):
    """Completed land sales the appraiser knows of: total price, area and date only, so that no names can be typed in."""
    if use_type != "land":
        _bad("known_sales is for land only")
    if not isinstance(v, list) or len(v) > MAX_KNOWN_SALES:
        _bad(f"known_sales must be a list of up to {MAX_KNOWN_SALES} sales")
    out = []
    for i, x in enumerate(v, 1):
        if not isinstance(x, dict) or set(x) != {"price", "area_m2", "date"}:
            _bad(f"known_sales {i}: price, area_m2 and date are required, and nothing else")
        x = dict(x)
        try:
            price, area = _num(x, "price", 1, required=True), _num(x, "area_m2", 1, 5e7, required=True)
        except InvalidProperty as e:
            _bad(f"known_sales {i}: {e}")
        try:
            date = pd.Timestamp(dt.date.fromisoformat(x["date"]))
        except (TypeError, ValueError):
            _bad(f"known_sales {i}: date must be YYYY-MM-DD")
        if not 0 <= (now - date).days <= MAX_AGE_DAYS:
            _bad(f"known_sales {i}: the sale must be within the last {MAX_AGE_DAYS} days")
        if not LAND_PPM2[0] <= price / area <= LAND_PPM2[1]:
            _bad(f"known_sales {i}: {price / area:,.0f} per m2 is not a plausible land price; price is the total in EGP")
        out.append({"price": price, "area_m2": area, "date": str(date.date()), "price_per_m2": price / area})
    if len({tuple(x.values()) for x in out}) < len(out):
        _bad("known_sales: the same sale is entered twice")
    return out


def _within_city_factor(d):
    """How far apart land prices sit inside one city: the ratio that TARGET_COVERAGE of pairs stay within, each city counting once. None: too few cities.

    The same range serves several sales: with 2 or 3 of them the measured ratio was 2.3 and 2.6 against 2.6 for one (28 December 2026), so no gain could be shown.
    """
    ratios, weights = [], []
    for _, g in d.groupby("city"):
        p = np.log(g.drop_duplicates(["source_url", "price_per_m2"]).price_per_m2.to_numpy(float))
        x = np.abs(p[:, None] - p[None, :])[np.triu_indices(len(p), 1)]
        if len(x):
            ratios.append(x), weights.append(np.full(len(x), 1 / len(x)))
    if len(ratios) < 10:
        return None
    x, w = np.concatenate(ratios), np.concatenate(weights)
    i = np.argsort(x)
    return float(np.exp(x[i][np.searchsorted(np.cumsum(w[i]) / w.sum(), TARGET_COVERAGE)]))


def _bad(text):
    raise InvalidProperty(text)


def _choice(name, v, allowed):
    if v not in allowed:
        _bad(f"{name} must be one of {', '.join(allowed)}")


def _ring(cell):
    ring = [[round(lon, 6), round(lat, 6)] for lat, lon in h3.cell_to_boundary(cell)]
    if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1])) < 0:  # GeoJSON outer rings run counter-clockwise
        ring.reverse()
    return ring + ring[:1]


def places_equal(a, b):
    from thameen_data.places import normalize
    strip = lambda x: normalize(GOVERNORATES_EN.get(str(x).lower().replace("governorate", "").strip(), x)).removeprefix("محافظه ").strip()
    return strip(a) == strip(b)


def _sensitivity(a, invert=False):
    """How far the value moves when one assumption goes to either end of its range."""
    out = []
    for k, x in a.items():
        f = _EFFECT[k]
        if not x["mid"] and k not in ("vacancy", "expense_ratio"):
            continue
        r = sorted((f(x[e]) / f(x["mid"])) ** (-1 if invert else 1) for e in ("low", "high"))
        out.append({"name": msg(*PARAMS[k]), "effect_pct": None, "range_pct": [round(100 * (v - 1), 1) for v in r]})
    return sorted(out, key=lambda i: i["range_pct"][0] - i["range_pct"][1])
