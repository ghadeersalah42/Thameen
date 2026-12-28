"""One-off: Kaggle set manarhamada/egypt-house-pricing (Aqarmap sale adverts, February 2026) -> an inbox file.

Approved by the team leader on 2026-12-28. Run: python import_aqarmap.py ZIP INBOX
The set gives price, area, rooms, baths, floor, finishing, a neighbourhood point and the advert's address on the site. It does not give the
kind of unit, the date or the way of paying: only adverts that state a floor are kept and read as flats, the date is the day the file was
made, and payment is "unknown". Homes in compounds are left out: they came out 8% (median) to 23% (mean) above our cash adverts for the same
compounds, which are mostly developers' prices over years. A developer's list (one area, one price per m2) counts once. The other Aqarmap set on Kaggle (mohamedabdomm2/egypt-houcing-data) is a copy of part of this one.
No names, phones, titles or links to the advert are stored: only the advert's number.
"""
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://www.kaggle.com/datasets/manarhamada/egypt-house-pricing#"
READ_ON = "2026-02-19"
# the start of the address on the site -> our town; the longest match wins
TOWNS = {"cairo-new-cairo": "القاهرة الجديدة", "cairo-new-cairo-lmstqbl": "مدينة المستقبل", "cairo-new-cairo-madinaty": "مدينتي", "cairo-6th-of-october": "6 أكتوبر",
         "cairo-6th-of-october-hadaeq-october": "حدائق أكتوبر", "cairo-el-sheikh-zayed-city": "الشيخ زايد", "cairo-new-administrative-capital": "العاصمة الإدارية الجديدة",
         "cairo-el-maadi": "المعادي", "cairo-nasr-city": "مدينة نصر", "cairo-el-shorouk": "الشروق", "cairo-el-mohandesen": "المهندسين", "cairo-al-oubour": "العبور", "cairo-faisal": "الهرم",
         "cairo-el-haram": "الهرم", "cairo-hadayek-el-ahram": "حدائق الأهرام", "cairo-new-heliopolis": "هليوبوليس الجديدة", "cairo-heliopolis": "مصر الجديدة", "cairo-heliopolis-sheraton": "النزهة",
         "cairo-elnozha": "النزهة", "cairo-mokattam": "المقطم", "cairo-badr-city": "بدر", "cairo-dokki": "الدقي", "cairo-old-cairo": "مصر القديمة", "cairo-manial": "مصر القديمة",
         "cairo-el-agouza": "العجوزة", "cairo-al-zamalek": "الزمالك", "cairo-helwan": "حلوان", "alexandria": "الإسكندرية", "red-sea": "الغردقة", "north-coast": "الساحل الشمالي",
         "ain-elsokhna": "العين السخنة", "sharm-el-sheikh": "شرم الشيخ", "damietta-mdyn-dmyt": "دمياط الجديدة", "dakahlia-new-mansoura": "المنصورة الجديدة", "suez": "السويس",
         "port-said": "بورسعيد", "qalyubia-shubra-el": "شبرا الخيمة", "ras-sedr": "رأس سدر"}
FINISH = {"بدون تشطيب": "none", "نصف تشطيب": "semi", "لوكس": "full", "سوبر لوكس": "full", "اكسترا سوبر لوكس": "luxury"}
slug = lambda x: re.sub(r"[^a-z0-9]+", "-", str(x).lower()).strip("-")


def town(s):
    return next((TOWNS[k] for k in sorted(TOWNS, key=len, reverse=True) if (s + "-").startswith(k + "-")), None)


def known(inbox):
    """(town -> compound names, town -> district names) already in our adverts, longest first, so the same place keeps one name."""
    k = pd.concat([pd.read_csv(inbox / f, encoding="utf-8-sig", low_memory=False)[["city", "district", "compound"]] for f in ("kaggle_property_finder.csv", "kaggle_compounds_2026.csv")])
    names = lambda c: k.dropna(subset=[c]).groupby("city")[c].agg(lambda v: sorted({(slug(x), x) for x in v.value_counts().index[::-1] if len(slug(x)) >= 5}, key=lambda t: -len(t[0]))).to_dict()
    return names("compound"), names("district")


if __name__ == "__main__":
    src, inbox = map(Path, sys.argv[1:3])
    z = zipfile.ZipFile(src)
    d = pd.concat([pd.read_csv(z.open(n)) for n in z.namelist()], ignore_index=True)
    d["id"] = d.URL.str.extract(r"listing/(\d+)")[0]
    d["slug"] = d.URL.str.extract(r"listing/\d+-for-sale-([a-z0-9-]*)")[0]
    n = {"read": len(d)}
    d = d.drop_duplicates("id", keep="last")
    n["same advert twice"] = n["read"] - len(d)
    d["price_egp"], d["area_m2"] = pd.to_numeric(d.Price.str.replace(r"[^\d.]", "", regex=True)), d.Area
    d["city"] = d.slug.map(lambda s: town(s) if isinstance(s, str) else None)
    d["floor"] = pd.to_numeric(d.Floor.replace("الارضي", 0), errors="coerce")
    for why, ok in (("developer page or no town", d.city.notna()), ("no floor, so the kind of unit is not known", d.floor.notna()), ("floor above 40", d.floor <= 40),
                    ("implausible area or price", d.area_m2.between(25, 600) & (d.price_egp / d.area_m2).between(5_000, 600_000))):
        n[why] = int((~ok & d.keep).sum()) if "keep" in d else int((~ok).sum())
        d["keep"] = ok & d.get("keep", True)
    d = d[d.keep]
    comp, dist = known(inbox)
    find = lambda names, r: next((name for s, name in names.get(r.city, ()) if f"-{s}-" in f"-{r.slug}-"), None)
    d["compound"] = [find(comp, r) if re.search("compounds|resorts|compound|resort", r.slug) else None for r in d.itertuples()]
    place = d.Address.str.split("/").str[-1].str.strip()
    d["compound"] = d.compound.fillna(place.where(place.str.contains("كمبوند|منتجع", na=False)))
    d["district"] = [find(dist, r) for r in d.itertuples()]
    d["district"] = d.district.fillna(place.where(d.compound.isna()))
    n["in a compound or resort"], d = int(d.compound.notna().sum()), d[d.compound.isna() & ~d.slug.str.contains("compound|resort|residence")]
    unit = ["city", "district", "compound", "Rooms", "area_m2", "floor"]
    again = d.assign(p=(np.log(d.price_egp) / 0.02).round()).duplicated([*unit, "p"])
    n["repeat of the same unit"], d = int(again.sum()), d[~again]
    again = d.assign(p=(d.price_egp / d.area_m2).round(-2)).duplicated(["city", "district", "p"])
    n["same price per m2 in the same area"], d = int(again.sum()), d[~again]
    d = d.assign(source_url=BASE + d.id, collected_at=READ_ON, listing_date=READ_ON, deal_type="sale", price_basis="asking", payment_type="unknown", use_type="residential", subtype="شقة",
                 rooms=d.Rooms, bathrooms=d.Baths, finishing=d.Finishing.map(FINISH), lat=d.Lat, lon=d.Lon)
    d[["source_url", "collected_at", "listing_date", "deal_type", "price_basis", "price_egp", "payment_type", "use_type", "subtype", "area_m2", "rooms", "bathrooms", "floor", "finishing",
       "city", "district", "compound", "lat", "lon"]].to_csv(inbox / "kaggle_aqarmap.csv", index=False, encoding="utf-8-sig")
    print(n, "kept", len(d))
