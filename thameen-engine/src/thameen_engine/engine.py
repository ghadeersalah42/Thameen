"""valuate(property): the single entry point for the backend."""
import datetime as dt
import json
import threading

import numpy as np
import pandas as pd

from . import comparables as cmp
from . import income
from .config import MIN_SIMILAR, NEW_CITIES, OWN_WEIGHT, DATABASE_URL, DEAL_TYPES, FINISHING, FURNISHED, LABELS, LOGS, MIN_COMPARABLES, MIN_REAL_ROWS, MODELS, USE_TYPES, VIEW
from .data import add_features, km, load_ranges, load_training, places
from .messages import SUBTYPES, arabic, district_names
from .model import Markets, PriceContext, place_key
from .train import load_current, subset

DEFAULT_KIND = {"commercial": "محل", "office": "مكتب إداري", "industrial": "مصنع"}  # assumed when no subtype is given: the most common advert
POINT_KM = 30  # a map point this far from the city's centre is refused, or farther where the city's own adverts spread wider (team choice)
WEAK_COD = 40  # cross-validated COD above this: low confidence whatever the comparables (team choice)
LEVEL_TEXT = {"h3": ("نفس الخلية الجغرافية", "same map cell"), "area": ("نفس المنطقة", "same area"),
              "neighbours": ("المناطق المجاورة", "neighbouring areas"), "none": ("لا يوجد", "none")}


# the published nightly rates come from branded or resort hotels, and the engine does not know the hotel's class
HOTEL_CLASS_NOTE = {"ar": "سعر الليلة ونسبة الإشغال من فنادق كبيرة أو راقية، فالقيمة ممكن تكون أعلى من الحقيقي لو الفندق أبسط. دخّل سعر الليلة والإشغال الفعليين للفندق",
                    "en": "The nightly rate and occupancy come from large or upscale hotels, so the value can be too high for a simpler one. Enter the hotel's actual nightly rate and occupancy"}

ADVERTISED_NOTE = {"ar": "سعر الليلة وسيط أسعار معلنة على Booking.com لفنادق المدينة أو نفس عدد النجوم، لليلة واحدة في يونيو 2026، ونسبة الإشغال من فنادق كبيرة. دخّل سعر الليلة والإشغال الفعليين للفندق",
                   "en": "The nightly rate is the median advertised on Booking.com for hotels of the city or of the same star rating, for one night in June 2026, and the occupancy comes from large hotels. Enter the hotel's actual nightly rate and occupancy"}


def old_district(s):
    """A district of Greater Cairo that is not one of the new cities."""
    return s["governorate"] in income.GREATER_CAIRO and s["city"] not in NEW_CITIES and "الجديدة" not in s["city"]


class InvalidProperty(ValueError):
    """Bad input. str() is the English text; message holds both languages for the screen."""

    def __init__(self, en, ar=None):
        super().__init__(en)
        self.message = {"ar": ar or arabic(en), "en": en}


def _num(p, k, low=None, high=None, required=False):
    v = p.get(k)
    if v is None or v == "":
        if required:
            raise InvalidProperty(f"{k} is required")
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise InvalidProperty(f"{k} must be a number") from None
    if not np.isfinite(v) or (low is not None and v < low) or (high is not None and v > high):
        raise InvalidProperty(f"{k} is out of range")
    return v


def _text(v):
    return v if isinstance(v, str) else None


class Engine:
    def __init__(self, url=DATABASE_URL, models=MODELS):
        self.url, self.folder, self.version = url, models, None
        self.refresh()

    def refresh(self):
        """Reload prices, and the models if weekly retraining changed them. Call after the daily data update."""
        if (self.folder / "current.txt").read_text(encoding="utf-8").strip() != self.version:
            self.version, self.models, self.meta = load_current(self.folder)
        df = load_training(self.url)
        featured, _ = add_features(df)
        self.rows, self.ranges = featured, load_ranges(self.url)
        named = featured[featured.compound.notna() & (featured.geocode_precision == "exact") & ~featured.is_synthetic]
        points = named.groupby(place_key(named, "compound"))[["lat", "lon"]].median()
        self.compound_points = dict(zip(points.index, points.itertuples(index=False, name=None)))
        self.compounds = {c: sorted(set(g.compound)) for c, g in named.groupby("city")}  # for the form's drop-down list
        real = featured[~featured.is_synthetic]
        self.known = {k: {(c, str(v).casefold().strip()): v for c, v in real[["city", k]].dropna().drop_duplicates().itertuples(index=False)} for k in ("district", "compound")}
        self.subtypes = {u: set(g.subtype.dropna()) for u, g in real.groupby("use_type")}
        at = real[real.geocode_precision == "exact"]
        centre = at.city.map(places().coords)
        at, centre = at[centre.notna()], centre[centre.notna()]
        far = pd.Series(km(at.lat, at.lon, centre.str[0].astype(float), centre.str[1].astype(float)), at.index).groupby(at.city)
        self.reach = (1.5 * far.quantile(0.99)[far.size() >= 30]).to_dict()
        self.contexts, markets = {}, Markets(real)
        for name in self.models:
            d, basis = subset(self.rows, *name.rsplit("_", 1))
            if basis == self.meta["models"][name]["basis"]:
                self.contexts[name] = PriceContext(d, markets if basis == "real" else None)

    def _subject(self, p):
        use, deal = p.get("use_type"), p.get("deal_type", "sale")
        if use not in USE_TYPES:
            raise InvalidProperty(f"use_type must be one of {', '.join(USE_TYPES)}")
        if deal not in DEAL_TYPES:
            raise InvalidProperty("deal_type must be sale or rent")
        city = places().city(p.get("city") or "")
        if not city:
            raise self._unknown_city(p.get("city"))
        for k, codes in (("finishing", FINISHING), ("view", VIEW), ("furnished", FURNISHED)):
            if p.get(k) not in (None, *codes):
                raise InvalidProperty(f"{k} must be one of {', '.join(codes)}")
        stars = _num(p, "star_rating", 1, 5)
        if stars is not None and (use != "hotel" or stars != int(stars)):
            raise InvalidProperty("star_rating is a whole number from 1 to 5, for hotels only")
        lat, lon = _num(p, "lat", 21, 33), _num(p, "lon", 24, 38)
        compound = _text(p.get("compound"))
        if compound and (lat is None or lon is None):  # a known compound gives the point
            lat, lon = self.compound_points.get(place_key(pd.DataFrame([{"city": city, "compound": compound}]), "compound")[0], (None, None))
        exact = lat is not None and lon is not None
        notes = []
        district, compound = (self._known_name(k, city, _text(p.get(k)), notes) for k in ("district", "compound"))
        subtype = p.get("subtype")
        if use in SUBTYPES and _text(subtype):
            subtype = SUBTYPES[use].get(subtype.casefold().strip(), subtype.strip())
            if subtype not in self.subtypes.get(use, ()):
                notes.append({"ar": f"النوع \"{subtype}\" مش موجود في بياناتنا، فاتحسب كأنه مش مكتوب", "en": f"\"{subtype}\" is not a kind of unit in the data, so it was treated as not given"})
                subtype = None
        if exact:
            self._check_point(city, lat, lon)
        if not exact:
            lat, lon = places().coords.get(city, (np.nan, np.nan))
        return {"use_type": use, "deal_type": deal, "city": city, "governorate": places().governorate.get(city),
                "area_m2": _num(p, "area_m2", 1, 5e7, required=True), "subtype": subtype, "rooms": _num(p, "rooms", 0, 5000),
                "district": district, "compound": compound, "notes": notes, "bathrooms": _num(p, "bathrooms", 0, 5000), "furnished": p.get("furnished") or ("no" if use == "residential" else None),  # unfurnished unless stated
                "star_rating": None if stars is None else int(stars),
                "floor": _num(p, "floor", -5, 200), "building_age": _num(p, "building_age", 0, 300),
                "outdoor_area_m2": _num(p, "outdoor_area_m2", 0, 5e7) or None,  # 0 means none, which adverts leave unsaid
                "finishing": p.get("finishing"), "view": p.get("view"), "price_basis": p.get("price_basis", "gov_offer" if use == "land" else "asking"),
                "lat": lat, "lon": lon, "exact_location": exact, "geocode_precision": "exact" if exact else "city"}

    def _unknown_city(self, text):
        """The refusal says what to write instead when the name is a governorate or a district we know."""
        if not _text(text) or not text.strip():
            return InvalidProperty("city is required")
        gov = places().governorate
        from thameen_data.places import normalize
        name = normalize(text)
        if name in {normalize(g) for g in gov.values()}:
            inside = [c for c, g in gov.items() if normalize(g) == name][:4]
            return InvalidProperty(f"{text} is a governorate: give the city or area inside it", f"{text} محافظة. اكتب المدينة أو المنطقة جواها، زي: {'، '.join(inside)}")
        typed, _ = district_names()
        where = next(((c, d) for (c, n), d in typed.items() if n == name), None) or next(((c, d) for (c, n), d in self.known["district"].items() if n == name), None)
        if where:
            return InvalidProperty(f"{text} is a district of {where[0]}: put {where[0]} in city and {text} in district", f"{text} منطقة جوه {where[0]}. اكتب {where[0]} في المدينة، و{text} في الحي")
        return InvalidProperty(f"{text} is not in the list of cities", f"{text} مش في قايمة المدن عندنا. اختار من القايمة، أو أقرب مدينة ليها")

    def _known_name(self, kind, city, text, notes):
        """The district or compound as the adverts write it. A name we do not know moves no price, so the answer says so instead of seeming to use it."""
        if not text or not text.strip():
            return None
        name = text.casefold().strip()
        if kind == "district":
            from thameen_data.places import normalize
            name = district_names()[0].get((city, normalize(text)), name).casefold()
        found = self.known[kind].get((city, name))
        if found is None and places().city(text) != city:  # typing the city again as its district is harmless
            ar, en = ("الحي", "district") if kind == "district" else ("الكمبوند", "compound")
            notes.append({"ar": f"{ar} \"{text.strip()}\" مش موجود في إعلاناتنا في {city}، فما أثرش على الرقم. اختاره من القايمة لو موجود", "en": f"The {en} \"{text.strip()}\" is not in our adverts of {city}, so it did not move the figure. Pick it from the list if it is there"})
        return found

    def _check_point(self, city, lat, lon):
        here = places().coords.get(city)
        if here is None:
            return
        far, limit = float(km(lat, lon, *here)), max(POINT_KM, self.reach.get(city, 0))
        if far > limit:
            raise InvalidProperty(f"the map point is {far:,.0f} km from {city}: check the point or the city", f"النقطة على الخريطة بعيدة {far:,.0f} كم عن {city}. راجع مكان النقطة أو اسم المدينة")

    def _outside_sizes(self, s, d):
        """A size no advert of this kind comes near: the model can only repeat its nearest advert there, so the answer must not look sure."""
        same = d[d.subtype == s["subtype"]] if s["subtype"] else d
        same = same if len(same) >= MIN_REAL_ROWS else d
        low, high = same.area_m2.min(), same.area_m2.max()
        if low <= s["area_m2"] <= high:
            return None
        return {"ar": f"المساحة برّه مساحات الأسعار اللي عندنا للنوع ده ({low:,.0f} إلى {high:,.0f} متر)، فالرقم مش موثوق", "en": f"The area is outside the sizes in our prices of this kind ({low:,.0f} to {high:,.0f} m2), so the figure is not reliable"}

    def _typical_place(self, s, d):
        """Homes, shops, offices and industrial units given without a point: price them where the adverts of the district or city are.

        Every advert the model learned from has a point, so without one it guesses badly (office rents in Nasr City came out three times
        the median, and home rents twice the advert when only the city was given). Every home advert also states its type and bathrooms,
        so those left empty are taken from homes of about the same size in the city. Used for the price only: the location shown to the
        user stays the city centre.
        """
        if s["use_type"] == "residential":
            alike = d[(d.city == s["city"]) & d.area_m2.between(0.8 * s["area_m2"], 1.25 * s["area_m2"])]
            out = {}
            if len(alike) >= MIN_COMPARABLES:
                if not s["subtype"]:
                    out["subtype"] = alike.subtype.mode().iloc[0]
                    alike = alike[alike.subtype == out["subtype"]]
                if s["bathrooms"] is None and alike.bathrooms.notna().any():
                    out["bathrooms"] = float(alike.bathrooms.median())
        elif s["use_type"] in DEFAULT_KIND:
            out = {} if s["subtype"] else {"subtype": DEFAULT_KIND[s["use_type"]]}
        else:  # land: prices that name a district sit at the middle of its home adverts, so a plot that names one is priced there
            at = places().district_point(s["city"], s["district"]) if s["use_type"] == "land" and s["district"] and not s["exact_location"] else None
            return {"lat": at[0], "lon": at[1]} if at else {}
        if s["exact_location"]:
            return out
        near = d[(d.city == s["city"]) & (d.geocode_precision == "exact")]
        if s["district"]:
            same = near[near.district.astype(object).astype(str).str.casefold() == s["district"].casefold().strip()]
            near = same if len(same) >= MIN_COMPARABLES else near
        if len(near) < MIN_COMPARABLES:
            return out
        return {**out, "lat": float(near.lat.median()), "lon": float(near.lon.median()), "geocode_precision": "exact"}

    def _city_level(self, s, place, m, ctx, at, p):
        """(low, mid, high, adverts used) for a property given by its city, size and type only, or None.

        The model learned from adverts that name their compound and point, so a question without them is pulled off the city's level
        (cross-validation on training rows: home rents came out at 0.77 of the advert, offices at 0.93). The level is then taken from the
        adverts of the same city, type and about the same size, which gives 0.98 to 1.00 and a smaller error. The model still says
        how much each detail the user did give is worth against those adverts.
        """
        if s["district"] or s["compound"] or s["exact_location"]:
            return None
        d = ctx.df
        d = d[(d.city == s["city"]) & (d.subtype == (s["subtype"] or place.get("subtype"))) & d.area_m2.between(0.75 * s["area_m2"], 1.33 * s["area_m2"])]
        if s["use_type"] == "residential" and s["deal_type"] == "rent":
            d = d[(d.furnished == "yes") == (s["furnished"] == "yes")]
        if len(d) < MIN_SIMILAR:
            return None
        usual = {}
        for f in ("rooms", "bathrooms", "floor", "outdoor_area_m2", "finishing", "view"):
            if s[f] is not None and d[f].notna().any():
                usual[f] = d[f].mode().iloc[0] if f in ("finishing", "view") else float(d[f].median())
        f = float(p.mid) / float(m.predict_mid(pd.DataFrame([{**s, **place, **usual, "listing_date": at}]), ctx)[0])
        mid, (lo, hi) = float(d.price_per_m2.median()), d.price_per_m2.quantile([0.1, 0.9])
        return f * min(lo, mid * p.low / p.mid), f * mid, f * max(hi, mid * p.high / p.mid), len(d)

    def _own_level(self, s, m, ctx, at):
        """(factor, prices used) that moves a home in an old district towards the one to four prices of that district, or None.

        With so few prices the model leans on the dearer districts around. Hiding adverts on training rows, this cut the error in old
        districts at one, two and four prices in both random splits; outside Greater Cairo it did not help, so it is not used there.
        """
        if s["use_type"] != "residential" or s["deal_type"] != "sale" or not old_district(s):
            return None
        d = ctx.df[ctx.df.city == s["city"]]
        if not 0 < len(d) < MIN_SIMILAR:
            return None
        asked = []
        for r in d.to_dict("records"):  # the same question the user would ask about each of them
            q = {k: r.get(k) for k in ("subtype", "area_m2", "rooms", "bathrooms", "floor", "finishing", "furnished")}
            q = self._subject({"use_type": "residential", "deal_type": "sale", "city": s["city"], **{k: v for k, v in q.items() if v is not None and v == v}})
            asked.append({**q, **self._typical_place(q, ctx.df), "listing_date": at})
        gap = np.log(d.price_per_m2.to_numpy() / m.predict_mid(pd.DataFrame(asked), ctx)).mean()
        return float(np.exp(gap * len(d) / (len(d) + OWN_WEIGHT))), len(d)

    def _reference(self, s):
        r = self.ranges[(self.ranges.city == s["city"]) & (self.ranges.use_type == s["use_type"]) & (self.ranges.deal_type == s["deal_type"])]
        r = r.sort_values("date", ascending=False)
        return [{"ppm2_min": None if pd.isna(x.ppm2_min) else x.ppm2_min, "ppm2_max": None if pd.isna(x.ppm2_max) else x.ppm2_max,
                 "price_basis": x.price_basis, "date": str(x.date)[:10], "source_url": x.source_url, "note": x.note} for x in r.itertuples()][:5]

    def valuate(self, prop, as_of=None, allow_synthetic=False):
        """Return the agreed contract. Never invents a price: with too little data, status is insufficient_data.

        allow_synthetic=True is for demos and interface work: the figures then come from generated rows,
        are marked data_basis="synthetic" and must not be shown as market values.
        """
        s, now = self._subject(prop), pd.Timestamp(as_of or dt.date.today()).normalize()
        key = f"{s['use_type']}_{s['deal_type']}"
        out = {"status": "insufficient_data", "use_type": s["use_type"], "deal_type": s["deal_type"], "city": s["city"], "compound": s["compound"], "area_m2": s["area_m2"],
               "currency": "EGP", "period": "month" if s["deal_type"] == "rent" else None, "value_low": None, "value_mid": None, "value_high": None,
               "price_per_m2": None, "confidence": None, "method": None, "data_basis": None, "top_factors": [], "comparables": [],
               "comparables_level": None, "reasons": [], "assumptions": {}, "market_reference": self._reference(s),
               "model_version": self.version, "data_as_of": None, "valued_at": str(now.date()),
               "disclaimer": {"ar": "تقدير استرشادي يساعد المقيّم، والقرار النهائي للجنة.",
                              "en": "Indicative estimate to assist the appraiser. The final decision rests with the committee."}}
        rent = _num(prop, "annual_rent", 0)
        if s["deal_type"] == "sale" and (rent or (s["use_type"] == "hotel" and s["rooms"])) and not (allow_synthetic and not rent):
            return self._income(out, s, rent, prop.get("assumptions"))

        ctx, info = self.contexts.get(key), self.meta["models"].get(key)
        basis = info["basis"] if info else None
        real = self.rows[(self.rows.use_type == s["use_type"]) & (self.rows.deal_type == s["deal_type"]) & ~self.rows.is_synthetic]
        if ctx is None or (basis == "synthetic" and not allow_synthetic):
            out["reasons"].append({"ar": f"بيانات غير كافية لهذا النوع: {len(real)} سعر حقيقي فقط، والحد الأدنى للموديل {MIN_REAL_ROWS}.",
                                   "en": f"Not enough data for this type: only {len(real)} real prices, and a model needs {MIN_REAL_ROWS}."})
            return out
        pool = self.rows[self.rows.is_synthetic == (basis == "synthetic")]
        found, level = cmp.find(s, pool, now)
        out["comparables_level"], out["data_basis"] = level, basis
        out["comparables"] = [{"id": r.id, "city": r.city, "district": _text(r.district), "compound": _text(r.compound), "subtype": _text(r.subtype), "area_m2": r.area_m2,
                               "price_per_m2": round(r.price_per_m2), "price_basis": r.price_basis, "date": str(r.listing_date.date()),
                               "adjustment_pct": None, "adjusted_price_per_m2": None, "similarity": round(float(r.similarity), 3), "distance_km": None if pd.isna(r.distance_km) else round(float(r.distance_km), 1),
                               "source_url": _text(r.source_url)} for r in found.itertuples()]
        out["data_as_of"] = str(pool[(pool.use_type == s["use_type"]) & (pool.deal_type == s["deal_type"])].listing_date.max().date())
        if level == "none":
            out["reasons"].append({"ar": f"بيانات غير كافية لهذا النوع في المنطقة: {len(found)} من {MIN_COMPARABLES} حالات مثل على الأقل.",
                                   "en": f"Not enough data for this type in the area: {len(found)} of at least {MIN_COMPARABLES} comparables."})
            return out
        priced_at = now
        if info.get("price_basis") == "asking":
            # Adverts stop at a date: price at that date instead of asking the model about months it has no prices for.
            # At least 1% of the adverts must be as new as that date: a few late ones must not make a February market look like December.
            adverts = ctx.df.listing_date[ctx.df.price_basis == "asking"]
            last = adverts.nlargest(-(-len(adverts) // 100)).min()
            priced_at, out["data_as_of"] = min(now, last), str(min(now, last).date())
        place = self._typical_place(s, ctx.df)
        row = pd.DataFrame([{**s, **place, "listing_date": priced_at}])
        m = self.models[key]
        p = m.predict(row, ctx).iloc[0].copy()
        similar = self._city_level(s, place, m, ctx, priced_at, p) if basis == "real" and info.get("price_basis") == "asking" else None
        if similar:
            p["low"], p["mid"], p["high"] = similar[:3]
        own = self._own_level(s, m, ctx, priced_at) if basis == "real" and not similar else None
        if own:
            p = p * own[0]
        out.update(status="ok", method="hedonic_model", price_per_m2=round(float(p.mid)),
                   **{f"value_{k}": round(float(p[k]) * s["area_m2"]) for k in ("low", "mid", "high")})
        expected = m.predict_known([c["id"] for c in out["comparables"]], ctx)
        for c in out["comparables"]:  # how far the property differs from the comparable, priced by the model: area, type, place, date and so on
            if c["id"] in expected:
                f = float(p.mid) / float(expected[c["id"]])
                c["adjustment_pct"], c["adjusted_price_per_m2"] = round(100 * (f - 1), 1), round(c["price_per_m2"] * f)
        shap_values, _ = m.explain(row, ctx)
        out["top_factors"] = _factors(shap_values.iloc[0], s)
        out["confidence"] = _confidence(p, found, level, now, basis, s["city"] in m.cities, info, s["deal_type"])
        out["confidence"]["reasons"] += s["notes"]
        size = self._outside_sizes(s, ctx.df)
        if size:
            out["confidence"].update(level="low", label={"ar": "منخفض", "en": "Low"})
            out["confidence"]["reasons"].insert(0, size)
        if "lat" in place:
            out["confidence"]["reasons"].append({"ar": "مفيش موقع محدد، فالسعر محسوب عند نقطة وسط إعلانات المنطقة. تحديد الموقع بيحسّن الدقة",
                                                 "en": "No exact location was given, so the price is for the middle of the area's adverts. A map point makes it more accurate"})
        if similar:
            out["confidence"]["reasons"].append({"ar": f"الحي أو الكمبوند مش مكتوب، فمستوى السعر من {similar[3]} إعلان لنفس النوع ومساحة قريبة في المدينة",
                                                 "en": f"No district or compound was given, so the price level comes from {similar[3]} adverts of the same type and about the same size in the city"})
        if own:
            out["confidence"]["level"], out["confidence"]["label"] = "low", {"ar": "منخفض", "en": "Low"}
            out["confidence"]["reasons"].append({"ar": f"أسعار الحي نفسه قليلة ({own[1]})، فالموديل اتظبط عليها بنسبة {100 * (own[0] - 1):+.0f}%",
                                                 "en": f"The district has few prices of its own ({own[1]}), and the model's figure was moved {100 * (own[0] - 1):+.0f}% towards them"})
        if "subtype" in place:
            out["confidence"]["reasons"].append({"ar": f"نوع الوحدة مش مكتوب، فافترضنا: {place['subtype']}", "en": "No kind of unit was given, so the most common one was assumed"})
        if "bathrooms" in place:
            out["confidence"]["reasons"].append({"ar": f"عدد الحمامات مش مكتوب، فافترضنا {place['bathrooms']:g} زي أغلب الوحدات القريبة في المساحة", "en": f"The number of bathrooms was not given, so {place['bathrooms']:g} was assumed, as in homes of about this size"})
        if (now - priced_at).days > 60:
            out["confidence"]["reasons"].append({"ar": f"القيمة بأسعار {priced_at.date()}، آخر تاريخ عندنا فيه إعلانات، ومن غير أي زيادة لحد النهارده",
                                                 "en": f"Valued at prices of {priced_at.date()}, the last date with adverts, with no uplift to today"})
        return out

    def _income(self, out, s, rent, overrides):
        try:
            a = income.assumptions(s["use_type"], s["governorate"], overrides, s["furnished"], s["city"], s["star_rating"])
        except ValueError as e:
            raise InvalidProperty(str(e)) from None
        if not a or s["use_type"] == "land":  # the land rate is a government rent rule, not a market yield for a leased plot
            raise InvalidProperty("the income approach does not cover this use type")
        if s["use_type"] == "hotel" and not rent:
            v = income.hotel_value(s["rooms"], a)
        else:
            if "vacancy" not in a:  # a hotel leased as a whole
                a["vacancy"] = {"low": 0.0, "mid": 0.0, "high": 0.0, "unit": "ratio", "status": "assumption", "source_url": None, "note": "Leased as a whole"}
                a["expense_ratio"] = {"low": 0.0, "mid": 0.0, "high": 0.0, "unit": "ratio", "status": "assumption", "source_url": None, "note": "Paid by the tenant"}
            a = {k: a[k] for k in ("vacancy", "expense_ratio", "cap_rate")}
            v = income.rented_value(rent, a)
        open_ = [k for k, x in a.items() if x["status"] == "assumption"]
        reasons = [{"ar": "القيمة محسوبة من الدخل، وليست من حالات بيع مثيلة.", "en": "The value comes from income, not from comparable sales."}]
        if any(a[k]["status"] != "appraiser" for k in ("adr", "occupancy") if k in a):
            reasons.append(ADVERTISED_NOTE if a.get("adr", {}).get("status") == "own_data" else HOTEL_CLASS_NOTE)
        if open_:
            reasons.append({"ar": "بعض الأرقام افتراضات من الفريق، ويجب أن يراجعها المقيّم.", "en": "Some figures are team assumptions the appraiser must review."})
        out.update(status="ok", method="income", data_basis="published_assumptions", assumptions=a, net_operating_income=round(v["noi"]),
                   price_per_m2=round(v["mid"] / s["area_m2"]), confidence={"level": "low", "label": {"ar": "منخفض", "en": "Low"}, "reasons": reasons},
                   **{f"value_{k}": round(v[k]) for k in ("low", "mid", "high")})
        return out


def _factors(v, s, k=5):
    """Largest SHAP effects as a percentage of price. Activities the plot does not have are grouped."""
    text = str(s.get("subtype") or "")
    from .config import ACTIVITIES
    import re
    named = {}
    for f, x in v.items():
        ar, en = LABELS.get(f, (f, f))
        if s["use_type"] == "residential" and (f.startswith("act_") or f == "activity_level"):
            ar, en = "نوع الوحدة", "Type of unit"
        elif f.startswith("act_") and not re.search(ACTIVITIES[f[4:]], text) or f == "activity_level":
            ar, en = "نوع النشاط", "Type of activity"
        named.setdefault((ar, en), 0.0)
        named[(ar, en)] += float(x)
    top = sorted(named.items(), key=lambda i: -abs(i[1]))[:k]
    return [{"name": {"ar": a, "en": e}, "effect_pct": round(100 * (np.exp(x) - 1), 1)} for (a, e), x in top]


def _confidence(p, found, level, now, basis, known_city, info, deal):
    width = float((p.high - p.low) / p.mid)
    age = float((now - found.listing_date).dt.days.median())
    pts, why = 0, []
    pts += 2 if width <= 0.4 else 1 if width <= 0.8 else 0
    pts += 2 if len(found) >= 5 and level in ("h3", "area") else 1
    pts += 2 if age <= 90 else 1 if age <= 180 else 0
    why.append({"ar": f"عرض النطاق {width:.0%} من القيمة المتوقعة", "en": f"Range width is {width:.0%} of the expected value"})
    why.append({"ar": f"{len(found)} حالات مثل من {LEVEL_TEXT[level][0]}", "en": f"{len(found)} comparables from the {LEVEL_TEXT[level][1]}"})
    why.append({"ar": f"وسيط عمر حالات المثل {age:.0f} يوم", "en": f"Median age of the comparables is {age:.0f} days"})
    lvl = "high" if pts >= 6 else "medium" if pts >= 4 else "low"
    cod = info.get("cv", {}).get("known_area", {}).get(info["algorithm"], {}).get("cod")
    if cod and cod > 15 and lvl == "high":
        lvl = "medium"
        why.append({"ar": "الموديل لم يصل بعد إلى معيار IAAO، لذلك أعلى درجة متاحة هي متوسط", "en": "The model does not meet the IAAO limit yet, so confidence is capped at medium"})
    if info.get("price_basis") == "asking":
        lvl = "medium" if lvl == "high" else lvl
        real = ("الإيجار الفعلي", "actual rents") if deal == "rent" else ("سعر البيع الفعلي", "actual sale prices")
        why.append({"ar": f"مبني على أسعار معلنة في إعلانات، و{real[0]} ممكن يبقى أقل", "en": f"Based on advertised asking prices; {real[1]} can be lower"})
        if deal == "sale" and info.get("payment_unknown", 0) > 0.5:
            why.append({"ar": "الإعلانات دي مش كاتبة كاش ولا تقسيط، فممكن يكون فيها أسعار تقسيط أعلى من الكاش", "en": "These adverts do not say cash or instalments, so some may be instalment prices above cash"})
    if not known_city:
        lvl = "low"
        why.append({"ar": "المنطقة جديدة على الموديل", "en": "The model has not seen this area"})
    if width > 1.2:
        lvl = "low"
    if cod and cod > WEAK_COD or info.get("basis") == "real" and not info.get("beats_baseline", True):
        lvl = "low"
        why.append({"ar": "الموديل ده لسه ضعيف: أخطاؤه في المراجعة كبيرة، أو ما كسبش وسيط أسعار المنطقة في كل الاختبارات", "en": "This model is still weak: its errors in validation are large, or it did not beat the area median in every check"})
    if basis == "synthetic":
        lvl = "low"
        why = [{"ar": "بيانات تجريبية: الرقم لاختبار النظام فقط وليس قيمة سوقية", "en": "Synthetic data: for testing the system only, not a market value"}]
    return {"level": lvl, "label": {"high": {"ar": "عالي", "en": "High"}, "medium": {"ar": "متوسط", "en": "Medium"}, "low": {"ar": "منخفض", "en": "Low"}}[lvl],
            "reasons": why}


_engine, _lock = None, threading.Lock()


def valuate(prop, **kw):
    """Module-level shortcut. Appends each estimate and its model version to logs/audit.jsonl."""
    global _engine
    with _lock:
        _engine = _engine or Engine()
    out = _engine.valuate(prop, **kw)
    LOGS.mkdir(exist_ok=True)
    line = {"at": dt.datetime.now().isoformat(timespec="seconds"), "input": {k: prop.get(k) for k in (
        "city", "area_m2", "subtype", "rooms", "bathrooms", "furnished", "floor", "finishing", "view", "building_age", "outdoor_area_m2", "star_rating", "annual_rent", "assumptions")},
        "compound": out["compound"] if out["compound"] in _engine.compounds.get(out["city"], ()) else None,  # known names only, no free text
        **{k: out[k] for k in ("use_type", "deal_type", "status", "method", "data_basis", "value_low", "value_mid", "value_high", "model_version", "data_as_of")}}
    with _lock, open(LOGS / "audit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return out
