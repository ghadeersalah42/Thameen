"""One-off: shop, factory and warehouse adverts of aqaryamasr.com -> an inbox file.

Read on 2026-12-28 on the team leader's decision: robots.txt allows the advert pages and the site's terms page has no clause against
reuse. A written request was e-mailed to the site the same day; if the answer is no, delete the inbox file and rebuild.
Input: det_*.jsonl (id, title, place, area, price, date, text without phones). Run: python import_aqaryamasr.py FOLDER INBOX
No names, phones, titles or texts are stored: only the advert's number.
Left out: instalments (no plan is given), yearly and open rents (it is not clear whether the price is per month or per year), adverts older
than two years, places outside our cities, prices per m2 outside the limits already used for the other commercial adverts, repeats.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

READ_ON, FROM = "2026-12-28", "2024-12-28"
KINDS = {"محلات": ("commercial", "محل"), "محل": ("commercial", "محل"), "ماركت": ("commercial", "محل"), "معرض": ("commercial", "معارض"), "مطعم": ("commercial", "مطعم"),
         "مقهى": ("commercial", "كافيه"), "مصنع": ("industrial", "مصنع"), "مستودع": ("industrial", "مخزن"), "ورشة": ("industrial", "ورشة")}
CITIES = {"مدينة بدر": "بدر", "العاصمة الادارية الجديدة": "العاصمة الإدارية الجديدة", "مدينه دمياط الجديده": "دمياط الجديدة", "حدائق الاهرام": "حدائق الأهرام",
          "التجمع الاول": "القاهرة الجديدة", "التجمع الخامس الشويفات": "القاهرة الجديدة", "مدينة الرحاب": "القاهرة الجديدة", "ميفيدا التجمع الخامس": "القاهرة الجديدة",
          "فيصل": "الهرم", "الأهرام": "الهرم", "الطالبيه": "الهرم", "المريوطية": "الهرم", "شيراتون": "النزهة", "المنيل": "مصر القديمة", "زهراء المعادى": "المعادي",
          "زهراء مدينة نصر": "مدينة نصر", "برج العرب الجديده": "برج العرب الجديدة", "مدينة السادات": "السادات", "مدينة المنيا الجديدة": "المنيا الجديدة", "بورفؤاد": "بورسعيد",
          "مركز المنصورة": "المنصورة", "قسم المنصورة": "المنصورة", "الساحل": "شبرا", "روض الفرج": "شبرا", "مركز الاسماعيلية": "الإسماعيلية",
          "مركز المحله الكبرى": "المحلة الكبرى", "قسم السويس": "السويس", "قسم الأربعين": "السويس", "المعادي الجديدة": "المعادي", "اللبيني": "الهرم"}
# the same limits as import_kaggle_commercial.py
PPM2 = {("commercial", "sale"): (10_000, 600_000), ("industrial", "sale"): (2_000, 100_000), ("commercial", "rent"): (60, 6_000), ("industrial", "rent"): (20, 1_000)}
AREA = {"commercial": (8, 5_000), "industrial": (50, 100_000)}
# read one by one: the text contradicts the price or the area
WRONG = {49797: "two plots and two prices", 49928: "the area is the sum of floors, the plot is 337 m2", 50985: "three shops, not a workshop",
         50615: "a whole building of ten floors", 46135: "the same shop as 50687", 51079: "the same shop as 50687"}
WORDS = {"رضي": 0.0, "رضى": 0.0, "أول": 1.0, "اول": 1.0, "ثاني": 2.0, "ثانى": 2.0, "تاني": 2.0, "تانى": 2.0, "ثالث": 3.0}
FLOOR = re.compile(r"\b(?:ال)?دور ?(?:ال)?[أا]?(رض[يى]|أول|اول|ثان[يى]|تان[يى]|ثالث)\b")
SEVERAL = re.compile(r"دورين|دوبلكس|ميزانين|أدوار|ادوار|بدروم|دور ?تان[يى] (?:داخل|ب)|\+")


def floor(text):
    """The floor when the advert names exactly one and the shop is on one level; otherwise empty, never guessed."""
    f = {WORDS[w] for w in FLOOR.findall(text)}
    return f.pop() if len(f) == 1 and not SEVERAL.search(text) else np.nan


INSTALMENTS = r"تقسيط|قسط|أقساط|اقساط|مقدم|سنوات|سنين"

if __name__ == "__main__":
    src, inbox = map(Path, sys.argv[1:3])
    d = pd.DataFrame([json.loads(l) for f in sorted(src.glob("det_*.jsonl")) for l in f.read_text("utf-8").splitlines()]).drop_duplicates("id")
    n = {"read": len(d)}

    def keep(m, why):
        global d
        n[why], d = int((~m).sum()), d[m].copy()

    known = set(pd.read_csv(inbox.parent / "reference/cities.csv", encoding="utf-8-sig").city)
    d["date"] = d.date.str.replace("/", "-")
    keep(d.date.fillna("") >= FROM, "older than two years or no date")
    keep(d.kind.isin(KINDS), "other types")
    keep(d.title.str.contains("كاش|الشهرى"), "instalments, yearly or open rent")
    d["body"] = d.text.fillna("").str.split("أكثر ما يميز").str[0]
    keep(~(d.deal.eq("للبيع") & d.body.str.contains(INSTALMENTS)), "sale text names instalments")
    keep(~d.id.isin(WRONG), "text contradicts the price or area")
    d["city"] = [CITIES.get(p, p) if CITIES.get(p, p) in known else ("الإسكندرية" if str(t).endswith("الإسكندرية") and p != "برج العرب" else None) for p, t in zip(d.place, d.title)]
    keep(d.city.notna(), "place outside our cities")
    d["price_egp"], d["area_m2"] = (pd.to_numeric(d[c].fillna("").str.extract(r"([\d,.]+)")[0].str.replace(",", ""), errors="coerce") for c in ("price", "area"))
    d["use"], d["subtype"] = d.kind.map(lambda k: KINDS[k][0]), d.kind.map(lambda k: KINDS[k][1])
    d["deal_type"] = np.where(d.deal.eq("للبيع"), "sale", "rent")
    d["ppm2"] = d.price_egp / d.area_m2
    lo, hi, a0, a1 = (pd.Series(x, d.index) for x in zip(*[(*PPM2[u, k], *AREA[u]) for u, k in zip(d.use, d.deal_type)]))
    keep(d.ppm2.between(lo, hi) & d.area_m2.between(a0, a1), "implausible area or price per m2")
    keep(~d.assign(p=(np.log(d.price_egp) / 0.02).round()).duplicated(["deal_type", "city", "area_m2", "p"]), "repeat of the same unit")
    o = pd.DataFrame(dict(source_url="https://aqaryamasr.com/realestate/" + d.id.astype(str), collected_at=READ_ON, listing_date=d.date, deal_type=d.deal_type, price_basis="asking",
                          price_egp=d.price_egp, payment_type="cash", use_type=d.use, subtype=d.subtype, area_m2=d.area_m2, floor=d.body.map(floor), city=d.city, district=d.place.where(d.place != d.city)))
    o.to_csv(inbox / "aqaryamasr.csv", index=False, encoding="utf-8-sig")
    print(n, "kept", len(o))
    print(o.assign(m=o.price_egp / o.area_m2).groupby(["use_type", "deal_type", "subtype"]).m.describe(percentiles=[.1, .5, .9]).round(0).drop(columns=["mean", "std"]).to_string())
