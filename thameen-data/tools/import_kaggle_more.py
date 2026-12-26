"""One-off: three more Kaggle sets -> inbox files with no names, agencies, titles, descriptions or links to the advert.

Approved by the team leader on 2026-12-26. Run: python import_kaggle_more.py FOLDER INBOX STUDY
Only the 2026 compounds set goes to INBOX and so into training. The other two go to STUDY (tested 2026-12-26):
- greater Cairo 2025: it is the only set with floor, view and year built, so a model reads "floor is filled in" as "advert of this set"
  and raises the price about 7% whatever the floor is. Used to measure effects within one place only.
- Property Finder 2023: prices three years old that did not improve the held-out error. Used for the price trend only.
FOLDER holds comp/sale.bin and comp/rent.bin (zaherelsiddik/egypt-real-estate-prices-compounds-2026), cairo/v1.bin and
cairo/v2.bin (mohamedebrahim88/greater-cairo-real-estate-prices-dataset) and pf23/pf.sqlite (ahmed121ashraf131/property-finder-egypt-data).
"""
import ast
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thameen_data.places import Places, normalize  # noqa: E402

SRC, INBOX, STUDY = map(Path, sys.argv[1:4])
text = (Path(__file__).parent / "import_kaggle.py").read_text(encoding="utf-8")
TOWNS, HOMES = (ast.literal_eval(re.search(rf"^{k}=(\{{.*\}})$", text, re.M).group(1)) for k in "TK")
TOWNS |= {"Hay Gharb": "الإسكندرية", "Al Dabaa": "الساحل الشمالي", "Fuka": "الساحل الشمالي", "El Shorouk": "الشروق", "New Cairo": "القاهرة الجديدة",
          "6th of October City": "6 أكتوبر", "6th of October": "6 أكتوبر", "Sheikh Zayed": "الشيخ زايد", "Mostakbal City": "مدينة المستقبل", "New Capital": "العاصمة الإدارية الجديدة",
          "Ain Sokhna": "العين السخنة", "Alexandria": "الإسكندرية", "North Coast": "الساحل الشمالي"}
HOMES |= {"Studio": "شقة"}
WORK = {"Retail": ("commercial", "محل"), "Shop": ("commercial", "محل"), "Show Room": ("commercial", "معارض"), "Restaurant": ("commercial", "مطعم"),
        "Office": ("office", "مكتب إداري"), "Office Space": ("office", "مكتب إداري"), "Administrative": ("office", "مكتب إداري"),
        "Medical": ("office", "عيادة"), "Clinic": ("office", "عيادة"), "Medical Facility": ("office", "مركز طبي")}
FINISH = {"Core & Shell": "none", "Without Finish": "none", "Semi-Finished": "semi", "Semi Finished": "semi", "Fully Finished": "full", "Lux": "full",
          "Super Lux": "full", "Extra Super Lux": "luxury"}
VIEWS = {"Main Street": "main_road", "Side Street": "street", "Garden": "garden", "Lake": "water", "Sea View": "water", "Nile View": "water"}
PLAN = r"instal|down ?payment|\bD\.?P\b|\d ?%|\byears?\b|\byrs?\b|\b\d+ ?y\b|تقسيط|قسط|مقدم|سنوات|سنين|سنه|سنة"
# plausible EGP per m2 (rent: per month), as in the two earlier importers
LIMITS = {("residential", "sale"): (5_000, 600_000), ("residential", "rent"): (40, 5_000), ("commercial", "sale"): (10_000, 600_000),
          ("commercial", "rent"): (60, 6_000), ("office", "sale"): (10_000, 600_000), ("office", "rent"): (60, 4_000)}
FIELDS = ["source_url", "collected_at", "listing_date", "deal_type", "price_basis", "price_egp", "payment_type", "down_payment", "installment_years", "use_type",
          "subtype", "area_m2", "rooms", "bathrooms", "floor", "finishing", "furnished", "view", "building_age", "city", "district", "compound", "lat", "lon"]


class Rows:
    """A table that remembers how many rows each rule left out."""

    def __init__(self, d):
        self.d, self.n = d.reset_index(drop=True), {"read": len(d)}

    def keep(self, rule, why):
        m = rule(self.d).fillna(False).astype(bool)
        self.n[why] = int((~m).sum())
        self.d = self.d[m].reset_index(drop=True)

    def plausible(self):
        def ok(d):
            lo, hi = zip(*[LIMITS[k] for k in zip(d.use_type, d.deal_type)])
            return (d.price_egp / d.area_m2).between(pd.Series(lo), pd.Series(hi)) & d.area_m2.between(20 if (d.use_type == "residential").all() else 8, 5_000)
        self.keep(ok, "implausible area or price per m2")
        self.keep(lambda d: ~d.assign(p=(np.log(d.price_egp) / 0.02).round()).duplicated(["deal_type", "city", "district", "compound", "subtype", "rooms", "area_m2", "p"]),
                  "repeat of the same unit")

    def save(self, name, folder):
        self.d.assign(price_basis="asking").reindex(columns=FIELDS).to_csv(folder / name, index=False, encoding="utf-8-sig")
        print(name, self.n, "kept", len(self.d))
        print(self.d.groupby(["use_type", "deal_type", "payment_type"]).size().to_string())


def split_place(d):
    """Town, district and compound from 'Compound, Area, Town, Governorate'."""
    p = d.place.str.split(", ")
    d["town"], d["city"] = p.str[-2], p.str[-2].map(TOWNS)
    d["compound"] = p.str[0].where(p.str.len() >= 3)
    d["district"] = [x[-3] if len(x) >= 4 else (x[0] if len(x) == 3 else None) for x in p]
    coast = d.city.eq("الساحل الشمالي")
    d.loc[coast, "district"] = d.town[coast] + " - " + d.district[coast].fillna("")


def compounds_2026():
    r = pd.concat([pd.read_csv(SRC / f"comp/{k}.bin", low_memory=False) for k in ("sale", "rent")], ignore_index=True).rename(columns={"city": "city_en", "district": "area_en"})
    r["place"] = r.address
    split_place(r)
    nawy = r.portal.eq("Nawy")
    gouna = r.address.str.contains("Hurghada|Gouna|Makadi|Sahl Hasheesh", case=False)
    own = r.city_en.map(TOWNS).where(~r.city_en.eq("Red Sea"), pd.Series(np.where(gouna, "الغردقة", None), r.index))
    r["city"] = r.city.where(~nawy, own)
    r["compound"], r["district"] = r.compound.where(~nawy, r.compoundName), r.district.where(~nawy, None)
    kind = r.propertyType.where(~r.propertyType.isin(["Commercial", "Medical"]), r.title.str.split(",").str[0])
    r["use_type"] = kind.map(lambda k: "residential" if k in HOMES else WORK.get(k, (None,))[0])
    r["subtype"] = kind.map(lambda k: HOMES.get(k) or WORK.get(k, (None, None))[1])
    r["deal_type"], r["price_egp"], r["area_m2"] = r.listingType, r.priceEgp, r.areaSqm
    r["rooms"], r["lat"], r["lon"] = r.bedrooms, r.latitude, r.longitude
    r["finishing"], r["furnished"] = r.finishingStatus.map(FINISH), r.furnished.map({True: "yes", False: "no", "True": "yes", "False": "no"})
    r["source_url"] = "https://www.kaggle.com/datasets/zaherelsiddik/egypt-real-estate-prices-compounds-2026#" + r.listingId
    r["collected_at"], r["listing_date"] = r.snapshotDate, r.listedAt.str[:10].fillna(r.snapshotDate)
    # some down payments are typed as a percentage
    r["down_payment"] = np.where(r.downPaymentEgp <= 100, r.priceEgp * r.downPaymentPercent / 100, r.downPaymentEgp)
    r["installment_years"] = r.installmentYears
    sale = r.deal_type.eq("sale")
    r["payment_type"] = np.where(~sale, "cash", r.paymentMethod.str.lower().fillna("unknown"))
    x = Rows(r)
    x.keep(lambda d: d.use_type.notna(), "land, buildings, bulk or rare types")
    x.keep(lambda d: d.city.notna(), "town outside the mapped list")
    x.keep(lambda d: d.payment_type.ne("installments") | (d.down_payment.notna() & (d.installment_years > 0)), "instalments with no down payment or no years")
    x.keep(lambda d: d.payment_type.ne("installments") | ((d.price_egp - d.down_payment) / (d.installment_years * 12) / d.monthlyInstallmentEgp).between(0.95, 1.05)
           | (d.downPaymentEgp <= 100), "instalment plan that does not add up to the price")
    x.keep(lambda d: ~(d.deal_type.eq("sale") & d.payment_type.ne("installments") & d.title.fillna("").str.contains(PLAN, case=False)), "title names instalments but no plan is given")
    x.plausible()
    x.d.loc[x.d.payment_type.ne("installments"), ["down_payment", "installment_years"]] = np.nan
    x.save("kaggle_compounds_2026.csv", INBOX)
    return x.d


def points(known):
    """(city, compound) -> median point, and compound -> city for compounds found in one city only."""
    k = pd.concat([known, pd.read_csv(INBOX / "kaggle_property_finder.csv", encoding="utf-8-sig", low_memory=False)])[["city", "compound", "lat", "lon"]].dropna(subset=["city", "compound"])
    k["c"] = k.compound.map(short)
    g = k.groupby("c").city.agg(["nunique", "first", "size"])
    return k.dropna().groupby(["city", "c"])[["lat", "lon"]].median(), g[(g["nunique"] == 1) & (g["size"] >= 3)]["first"].to_dict()


def short(x):
    return re.sub(r"\b(compound|كمبوند|كومباوند)\b", "", normalize(x)).strip()


def with_points(d, pt):
    at = pt.reindex(pd.MultiIndex.from_arrays([d.city, d.compound.map(short)]))
    d["lat"], d["lon"] = at.lat.to_numpy(), at.lon.to_numpy()


def cairo_2025(pt, city_of):
    a, b = pd.read_csv(SRC / "cairo/v1.bin", encoding="latin-1"), pd.read_csv(SRC / "cairo/v2.bin", encoding="utf-8-sig")
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    a = pd.DataFrame(dict(price=num(a.price), area=num(a.area_sqm), floor=num(a.floor_level.replace("Ground", "0")), year=a.year_built, view=a.view, finishing=a.finishing_type.map(FINISH)))
    a = a[~a.duplicated(["price", "area", "floor", "year", "view"], keep=False)]  # finishing is only in the first file, the place only in the second
    b = pd.DataFrame(dict(price=b.Price_Numeric, area=b.Area, floor=b["Floor Level"], year=b["Year Built"], view=b.View, rooms=b.Rooms, bathrooms=num(b.Bathrooms), pay=b["Payment Method"], place=b.Location, row=b.index))
    b = b.merge(a, on=["price", "area", "floor", "year", "view"], how="left")
    p = Places()
    b["city"] = b.place.map(lambda s: p.city(s) or city_of.get(short(s)) if isinstance(s, str) else None)
    b["compound"] = b.place.where(b.place.map(lambda s: isinstance(s, str) and p.city(s) is None))
    b["source_url"] = "https://www.kaggle.com/datasets/mohamedebrahim88/greater-cairo-real-estate-prices-dataset#row" + b.row.astype(str)
    b["collected_at"] = b["listing_date"] = "2025-12-22"  # the file's date: the adverts carry none
    b["deal_type"], b["use_type"], b["subtype"], b["district"] = "sale", "residential", "شقة", None
    b["price_egp"], b["area_m2"], b["view"] = b.price, b.area, b.view.map(VIEWS)
    b["building_age"] = (2025 - b.year).clip(lower=0).where(b.year.between(1900, 2035))
    b["floor"] = b.floor.where(b.floor <= 40)
    b["payment_type"] = b.pay.map({"Cash": "cash", "Cash or Installments": "unknown"})
    x = Rows(b)
    x.keep(lambda d: d.city.notna(), "place missing or not recognised with certainty")
    x.keep(lambda d: d.payment_type.notna(), "instalments only and no plan is given")
    with_points(x.d, pt)
    x.plausible()
    x.save("kaggle_greater_cairo_2025.csv", STUDY)


def property_finder_2023(pt):
    q = sqlite3.connect(f"file:{(SRC / 'pf23/pf.sqlite').as_posix()}?mode=ro", uri=True)
    parts = []
    for t, deal in (("buy", "sale"), ("rent", "rent"), ("com", "rent")):
        when = '"Posting Time Id"'
        parts.append(pd.read_sql(f'''select f."Property Id" id, f.Price price, f.Area area_m2, f.Bathrooms bathrooms, {"null" if t == "com" else "f.Bedrooms"} rooms, f.Description title,
            {when} listing_date, l.Location place, p."Property Type" kind from facts_{t} f join locations_{t} l on l."Location ID" = f."Location Id"
            join property_types_{t} p on p."Property Type ID" = f."Property Type Id"''', q).assign(t=t, deal_type=deal))
    q.close()
    d = pd.concat(parts, ignore_index=True)
    split_place(d)
    com = d.t.eq("com")
    d["use_type"] = [WORK.get(k, (None,))[0] if c else ("residential" if k in HOMES else None) for k, c in zip(d.kind, com)]
    d["subtype"] = [WORK.get(k, (None, None))[1] if c else HOMES.get(k) for k, c in zip(d.kind, com)]
    d["price_egp"], d["listing_date"] = pd.to_numeric(d.price, errors="coerce"), d.listing_date.str.replace("/", "-")
    d["collected_at"], d["payment_type"] = "2023-12-21", np.where(d.deal_type.eq("sale"), "unknown", "cash")
    d["source_url"] = "https://www.kaggle.com/datasets/ahmed121ashraf131/property-finder-egypt-data#" + d.t + d.id.astype(str)
    x = Rows(d)
    x.keep(lambda d: d.price_egp > 0, "no price")
    x.keep(lambda d: d.use_type.notna(), "land, buildings, floors or rare types")
    x.keep(lambda d: d.city.notna(), "town outside the mapped list")
    x.keep(lambda d: ~(d.deal_type.eq("sale") & d.title.fillna("").str.contains(PLAN, case=False)), "title names instalments but no plan is given")
    with_points(x.d, pt)
    x.plausible()
    x.save("kaggle_property_finder_2023.csv", STUDY)


new = compounds_2026()
pt, city_of = points(new)
cairo_2025(pt, city_of)
property_finder_2023(pt)
