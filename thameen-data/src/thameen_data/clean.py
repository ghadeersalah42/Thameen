"""Turn raw rows into validated listings: parse, normalise, price, deduplicate, flag."""
import hashlib
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .config import DEAL_TYPES, PAYMENT_TYPES, PRICE_BASES, USE_TYPES
from .places import REF, normalize

# Accepted input columns. Anything else (names, phones, e-mails) is dropped on import.
COLUMNS = {
    "source_url": ["الرابط", "url"], "collected_at": ["تاريخ التجميع"], "listing_date": ["تاريخ الإعلان"],
    "deal_type": ["نوع العملية"], "price_basis": ["نوع السعر"], "price_egp": ["السعر"],
    "price_per_m2": ["سعر المتر"], "payment_type": ["طريقة الدفع"], "down_payment": ["المقدم"],
    "installment_years": ["سنوات التقسيط"], "use_type": ["نوع الاستخدام"], "subtype": ["النوع الفرعي", "activity"],
    "area_m2": ["المساحة"], "rooms": ["الغرف"], "bathrooms": ["الحمامات"], "floor": ["الدور"],
    "finishing": ["التشطيب"], "furnished": ["مفروش"], "view": ["الإطلالة"], "building_age": ["عمر المبنى"], "outdoor_area_m2": ["مساحة خارجية"], "city": ["المدينة"],
    "district": ["الحي", "المنطقة"], "compound": ["الكمبوند"], "lat": [], "lon": [],
    "description": ["الوصف"], "is_synthetic": [],
}
VALUES = {
    "deal_type": {"sale": "بيع تمليك للبيع", "rent": "ايجار للايجار"},
    "price_basis": {"asking": "اعلان معلن", "realized": "محقق مزاد", "gov_offer": "طرح حكومي"},
    "payment_type": {"cash": "كاش نقدي", "installments": "تقسيط اقساط", "unknown": "غير معروف"},
    "use_type": {"residential": "سكني", "commercial": "تجاري", "office": "اداري", "industrial": "صناعي",
                 "hotel": "فندقي", "land": "ارض اراضي"},
    "furnished": {"no": "لا", "partly": "جزئي", "yes": "نعم مفروش"},
    "finishing": {"none": "بدون", "semi": "نصف", "full": "كامل", "luxury": "سوبر فاخر"},
}
ALLOWED = {"deal_type": DEAL_TYPES, "price_basis": PRICE_BASES, "payment_type": PAYMENT_TYPES, "use_type": USE_TYPES}
HEADERS = {normalize(n): k for k, v in COLUMNS.items() for n in [k, *v]}
NUMERIC = ["price_egp", "price_per_m2", "down_payment", "installment_years", "area_m2", "rooms", "bathrooms",
           "floor", "building_age", "outdoor_area_m2", "lat", "lon"]
UNITS = {"فدان": 4200.83, "قيراط": 175.03}
_PHONE = re.compile(r"(?:\+?20[\s-]?|0)1[0125](?:[\s-]?\d){8}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def parse_number(v):
    """'2.5 مليون' -> 2500000.0, '١٢٠ م' -> 120.0, '1,200' -> 1200.0"""
    if v is None or isinstance(v, (int, float, np.number)):
        return float(v) if v is not None and v == v else np.nan
    s = str(v).translate(_DIGITS)
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s)
    if not m:
        return np.nan
    x = float(m.group().replace(",", ""))
    rest = normalize(s[m.end():])
    if rest.startswith(("مليون", "million")):
        return x * 1e6
    if rest.startswith(("الف", "thousand")):
        return x * 1e3
    return next((x * f for u, f in UNITS.items() if rest.startswith(normalize(u))), x)


def parse_value(field, v):
    n = normalize(v)
    for code, words in VALUES[field].items():
        if n == code or n in words.split():
            return code
    return None


def redact(s):
    if not isinstance(s, str):
        return None
    return _EMAIL.sub("[removed]", _PHONE.sub("[removed]", s.translate(_DIGITS)))


def standardize_columns(df):
    out = df.rename(columns={c: HEADERS[normalize(c)] for c in df.columns if normalize(c) in HEADERS})
    out = out[[c for c in out.columns if c in COLUMNS]]
    return out.loc[:, ~out.columns.duplicated()].reindex(columns=list(COLUMNS)).astype(object)


def load_sources():
    s = pd.read_csv(REF / "sources.csv")
    return s.set_index("domain")


def source_status(url, sources):
    """Return (source name, status). Subdomains inherit the parent's rule."""
    host = (urlparse(str(url)).hostname or "").lower()
    parts = host.split(".")
    for i in range(len(parts)):
        d = ".".join(parts[i:])
        if d in sources.index:
            return sources.at[d, "name"], sources.at[d, "status"]
    return host or None, "unknown"


def present_value(price, down, years, annual_rate):
    """Down payment plus equal monthly instalments, discounted at an effective annual rate."""
    n = int(round(years * 12))
    if n <= 0:
        return price
    monthly = (1 + annual_rate) ** (1 / 12) - 1
    inst = (price - down) / n
    return down + inst * (n if monthly == 0 else (1 - (1 + monthly) ** -n) / monthly)


def rate_on(date, rates):
    """CBE main operation rate valid on a date; earliest known rate for older dates."""
    r = rates.sort_values("valid_from")
    known = r[r.valid_from <= date]
    return (known if len(known) else r).iloc[-1 if len(known) else 0].main_operation_rate, len(known) > 0


WRONG_POINT_KM = 100  # an advert "in" 6th of October had a point off the coast of Africa
LONG_PLACES = {"الساحل الشمالي"}


def row_id(r):
    key = "|".join(str(r[c]) for c in ("source_url", "city", "district", "subtype", "use_type", "deal_type", "listing_date"))
    return hashlib.sha1(f"{key}|{r['area_m2']:.2f}|{r['price_egp']:.2f}".encode()).hexdigest()


def clean(raw, places, rates, sources, today):
    """Return (valid rows, rejected rows with a reason)."""
    df = raw.copy()
    df["is_synthetic"] = df.is_synthetic.map(lambda v: str(v).lower() in ("true", "1"))
    for c in NUMERIC:
        df[c] = df[c].map(parse_number).astype(float)
    for c in ("deal_type", "price_basis", "use_type", "payment_type"):
        df[c] = df[c].map(lambda v, c=c: parse_value(c, v))
    df["payment_type"] = df.payment_type.fillna("cash")
    for c in ("finishing", "furnished"):
        df[c] = df[c].map(lambda v, c=c: parse_value(c, v))
    for c in ("listing_date", "collected_at"):
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.normalize()
    df["collected_at"] = df.collected_at.fillna(today)
    df["raw_city"], df["city"] = df.city, df.city.map(places.city)
    df["description"] = df.description.map(redact)
    for c in ("district", "compound", "subtype", "view"):
        df[c] = df[c].map(lambda v: redact(re.sub(r"\s+", " ", v).strip()) if isinstance(v, str) else None)
    df["price_egp"] = df.price_egp.fillna(df.price_per_m2 * df.area_m2)
    host = df.source_url.map(lambda u: (urlparse(str(u)).hostname or "").lower())
    src = host.map({h: source_status(f"//{h}", sources) for h in host.unique()})
    df["source"] = np.where(df.is_synthetic, "synthetic", src.str[0])
    status = np.where(df.is_synthetic, "allowed", src.str[1])

    inst = df.payment_type == "installments"
    reasons = [
        (status == "needs_permission", "source needs written permission"),
        (status == "unknown", "source missing from sources.csv"),
        (df.city.isna(), "unknown city"),
        (df[["deal_type", "price_basis", "use_type"]].isna().any(axis=1), "missing or invalid category"),
        (df.listing_date.isna() | (df.listing_date > today), "missing or future date"),
        (~(df.area_m2 > 0) | ~(df.price_egp > 0), "area or price missing or not positive"),
        (inst & (df.down_payment.isna() | ~(df.installment_years > 0) | (df.down_payment > df.price_egp)
                 | (df.down_payment < 0)), "invalid installment plan"),
    ]
    df["reason"] = np.select([np.asarray(m, dtype=bool) for m, _ in reasons], [t for _, t in reasons], default="")
    bad, df = df[df.reason != ""], df[df.reason == ""].drop(columns=["reason", "raw_city"]).copy()
    if df.empty:
        return df, bad

    pv, approx, known_rates = [], [], {}
    for r in df.itertuples():
        if r.payment_type != "installments":
            pv.append(r.price_egp)
            approx.append(False)
            continue
        if r.listing_date not in known_rates:
            known_rates[r.listing_date] = rate_on(r.listing_date, rates)
        rate, exact = known_rates[r.listing_date]
        pv.append(present_value(r.price_egp, r.down_payment, r.installment_years, rate))
        approx.append(not exact)
    df["pv_price_egp"], df["_approx_rate"] = pv, approx
    df["price_per_m2"] = df.pv_price_egp / df.area_m2
    df["governorate"] = df.city.map(places.governorate)
    middle = df.city.map(lambda c: places.coords.get(c, (np.nan, np.nan)))
    off = 111.2 * np.hypot(df.lat - middle.str[0], (df.lon - middle.str[1]) * np.cos(np.radians(30)))
    exact = df.lat.notna() & df.lon.notna() & ~((off > WRONG_POINT_KM) & ~df.city.isin(LONG_PLACES))
    # without a point of its own: the district's middle, then the city's. Both count as "city": no distance to a road or school is read from them
    centre = pd.Series([places.district_point(c, x) or m for c, x, m in zip(df.city, df.district, middle)], df.index)
    df["geocode_precision"] = np.where(exact, "exact", np.where(centre.str[0].notna(), "city", "none"))
    df["lat"], df["lon"] = df.lat.where(exact, centre.str[0]), df.lon.where(exact, centre.str[1])
    df["id"] = [row_id(r) for r in df.to_dict("records")]
    return df.drop_duplicates("id"), bad


def find_duplicates(df, tol=0.02, min_text=80):
    """Ids of repeated adverts. The better price basis, then the newest advert, is kept.

    Rows of one government notice are separate plots even when size and price are close, so they are
    never compared with each other. Synthetic rows are generated once each and are skipped.
    """
    order = {"realized": 0, "gov_offer": 1, "asking": 2}
    d = df[~df.is_synthetic].assign(_o=lambda x: x.price_basis.map(order)).sort_values(
        ["_o", "listing_date"], ascending=[True, False])
    drop = set()
    for _, g in d.groupby(["city", "use_type", "deal_type"]):
        kept = {}  # (size, price) bucket -> rows; two values within the tolerance are at most one bucket apart
        step = -np.log(1 - tol)
        for r in g.itertuples():
            b, q = (int(np.floor(np.log(v) / step)) for v in (r.area_m2, r.pv_price_egp))
            text = normalize(" ".join(x for x in (r.district, r.compound, r.subtype, r.description) if isinstance(x, str)))
            for k, ktext in (x for i in (b - 1, b, b + 1) for j in (q - 1, q, q + 1) for x in kept.get((i, j), ())):
                one_notice = r.source_url == k.source_url and r.price_basis != "asking"
                other_compound = isinstance(r.compound, str) and isinstance(k.compound, str) and r.compound != k.compound
                # an advert that names no district says nothing about being the same unit as one on another site that does
                vague = r.source != k.source and any(isinstance(x, str) for x in (r.district, r.compound)) != any(isinstance(x, str) for x in (k.district, k.compound))
                if (not one_notice and not other_compound and not vague and abs(r.area_m2 - k.area_m2) <= tol * k.area_m2
                        and abs(r.pv_price_egp - k.pv_price_egp) <= tol * k.pv_price_egp
                        and fuzz.token_set_ratio(text, ktext) >= min_text):
                    drop.add(r.id)
                    break
            else:
                kept.setdefault((b, q), []).append((r, text))
    return drop


def add_quality_flags(df, min_group=10, z_max=3.5):
    """Mark, never delete: price outliers (robust z-score of log price/m2) and weak fields."""
    logp = np.log(df.price_per_m2)
    keys = [df.is_synthetic, df.city, df.use_type, df.deal_type]  # real prices are never judged by synthetic ones
    g = logp.groupby(keys)
    med = g.transform("median")
    mad = (logp - med).abs().groupby(keys).transform("median")
    z = 0.6745 * (logp - med) / mad.replace(0, np.nan)
    flags = {
        "price_outlier": (g.transform("size") >= min_group) & (z.abs() > z_max),
        "no_location": df.geocode_precision == "none",
        "approx_rate": df._approx_rate,
    }
    parts = pd.DataFrame({k: np.where(v, k, "") for k, v in flags.items()}, index=df.index)
    df["quality_flag"] = [",".join(x for x in r if x) for r in parts.itertuples(index=False)]
    return df.drop(columns="_approx_rate")


def held_out(df, share=0.25):
    """Stable random choice. Plots of one city at one price stay together, so no leakage."""
    key = df.city + "|" + df.price_per_m2.round().astype(int).astype(str)
    return key.map(lambda k: int(hashlib.sha1(k.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) < share


def unit_key(df):
    """Adverts of the same kind of unit in the same compound: agents often advertise one unit at several prices."""
    parts = df[["city", "district", "compound", "subtype", "rooms", "area_m2"]].astype(object).fillna("").astype(str)
    return pd.Series(["|".join(r) for r in parts.itertuples(index=False)], df.index, dtype=object)


def mark_test_set(df, asking_share=0.15):
    """Hold out real prices only. Adverts are held out by unit, so copies never sit on both sides."""
    asking = df.price_basis == "asking"
    h = unit_key(df[asking & ~df.is_synthetic]).map(lambda k: int(hashlib.sha1(k.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    df["is_test"] = ~df.is_synthetic & ~asking & held_out(df)
    df.loc[h.index[h < asking_share], "is_test"] = True
    return df
