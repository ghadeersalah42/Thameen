"""One-off: Kaggle commercial adverts -> one inbox file with no titles, images or links to the advert.

Input: commercial_buy.csv and commercial_rent.csv of mohammedhassan1112/egypt-property-finder (Property Finder adverts
read on 19 February 2026). Run: python import_kaggle_commercial.py FOLDER OUT.csv
"""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC, OUT = Path(sys.argv[1]), sys.argv[2]
text = (Path(__file__).parent / "import_kaggle.py").read_text(encoding="utf-8")
TOWNS = ast.literal_eval(re.search(r"^T=(\{.*\})$", text, re.M).group(1))  # the same town names as the homes
TOWNS |= {"New Damietta": "دمياط الجديدة", "New Mansoura": "المنصورة الجديدة", "Sharm El Sheikh": "شرم الشيخ", "15 May City": "15 مايو", "Hay Gharb": "الإسكندرية"}
KINDS = {"Shop": ("commercial", "محل"), "Retail": ("commercial", "محل"), "Restaurant": ("commercial", "مطعم"), "Cafeteria": ("commercial", "كافيه"),
         "Show Room": ("commercial", "معارض"), "Office Space": ("office", "مكتب إداري"), "Clinic": ("office", "عيادة"), "Medical Facility": ("office", "مركز طبي"),
         "Factory": ("industrial", "مصنع"), "Warehouse": ("industrial", "مخزن")}
# plausible EGP per m2 (rent: per month) and m2. Rents typed per m2 instead of per unit fall below the lower limit and are left out, not guessed
PPM2 = {("commercial", "sale"): (10_000, 600_000), ("office", "sale"): (10_000, 600_000), ("industrial", "sale"): (2_000, 100_000),
        ("commercial", "rent"): (60, 6_000), ("office", "rent"): (60, 4_000), ("industrial", "rent"): (20, 1_000)}
AREA = {"commercial": (8, 5_000), "office": (15, 10_000), "industrial": (50, 100_000)}

d = pd.concat([pd.read_csv(next(SRC.glob(f"commercial_{f}.csv*")), low_memory=False).assign(deal=k) for f, k in (("buy", "sale"), ("rent", "rent"))], ignore_index=True)
n = {"read": len(d)}


def keep(m, why):
    global d
    n[why], d = int((~m).sum()), d[m].copy()


p = d.location.str.split(", ")
d["town"] = p.str[-2]
keep(d.property_type.isin(KINDS), "land, whole buildings, floors, bulk or unclear types")
keep(d.town.isin(TOWNS), "town outside the mapped list")
keep(~((d.deal == "sale") & d.title.fillna("").str.contains(r"instal|down ?payment|\bD\.?P\b|\byears?\b|\byrs?\b|تقسيط|قسط|مقدم|سنوات|سنين", case=False)),
     "title names instalments: the price covers years and no plan is given")
d["use"], d["kind"] = d.property_type.map(lambda t: KINDS[t][0]), d.property_type.map(lambda t: KINDS[t][1])
d["ppm2"] = d.price / d["size"]
lim = [(*PPM2[u, k], *AREA[u]) for u, k in zip(d.use, d.deal)]
lo, hi, a0, a1 = (pd.Series(x, d.index) for x in zip(*lim))
keep(d.ppm2.between(lo, hi) & d["size"].between(a0, a1), "implausible area or price per m2")
d["pk"] = (np.log(d.price) / 0.02).round()
keep(~d.duplicated(["deal", "location", "kind", "size", "pk"]), "repeat of the same unit: same place, type, size and price")
p, city = d.location.str.split(", "), d.town.map(TOWNS)
d["compound"] = p.str[0].where(p.str.len() >= 3)
d["district"] = [x[-3] if len(x) >= 4 else (x[0] if len(x) == 3 else None) for x in p]
d["district"] = np.where(city.eq("الساحل الشمالي"), d.town + " - " + d.district.fillna(""), d.district)
o = pd.DataFrame(dict(source_url="https://www.kaggle.com/datasets/mohammedhassan1112/egypt-property-finder#" + d.id.astype(str), collected_at="2026-02-19",
                      listing_date="2026-02-19", deal_type=d.deal, price_basis="asking", price_egp=d.price, payment_type=np.where(d.deal == "sale", "unknown", "cash"),
                      use_type=d.use, subtype=d.kind, area_m2=d["size"], city=city, district=d.district, compound=d.compound, lat=d.latitude, lon=d.longitude))
o.to_csv(OUT, index=False, encoding="utf-8-sig")
print(n, "kept", len(o))
print(o.assign(m=o.price_egp / o.area_m2).groupby(["use_type", "deal_type", "subtype"]).m.describe(percentiles=[.1, .5, .9]).round(0).drop(columns=["mean", "std"]).to_string())
