"""One-off: all the other cash and monthly adverts of aqaryamasr.com (homes, offices, land, new shops) -> data/inbox/aqaryamasr_all.csv.

The site gave written permission by e-mail on 2026-12-29: all prices on the platform, for the Impact Hackathon. They asked that each price is
matched to its advert's date, so an advert whose photos were uploaded more than GAP days before or after its publishing date is left out:
it was edited or published again, and the price may belong to another date.
Input: all.jsonl (id, title, price, terms, date, img = photo date, text without phones). Run: python import_aqaryamasr_all.py FILE INBOX
No names, phones, titles or texts are stored: only the advert's number. Adverts already in aqaryamasr.csv are not repeated.
Left out: instalments, down payments, yearly, daily and open rents, homes in compounds (as in import_aqarmap.py: often developers' prices, and
the compound's name is not a field here), farm land, whole buildings (also when listed as a flat), single storeys and "other", places outside our cities, repeats.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from import_aqaryamasr import CITIES, INSTALMENTS, KINDS as SHOPS, PPM2 as SHOP_PPM2, AREA as SHOP_AREA, WRONG, floor as shop_floor

FROM, GAP = "2024-12-29", 60
KINDS = {**SHOPS, "شقة": ("residential", "شقة"), "دوبلكس": ("residential", "دوبلكس"), "فيلا": ("residential", "فيلا"), "تاون": ("residential", "تاون هاوس"),
         "شاليه": ("residential", "شاليه"), "مكتب": ("office", "مكتب إداري")}
LAND = {"سكنية": "سكني", "تجارية": "تجاري", "صناعية": "صناعي"}
# homes and land: about the 0.1% and 99.9% points of the prices already in the database, rounded outwards; offices as in import_kaggle_commercial.py
PPM2 = {**SHOP_PPM2, ("residential", "sale"): (3_000, 500_000), ("residential", "rent"): (20, 5_000), ("office", "sale"): (10_000, 600_000), ("office", "rent"): (60, 6_000),
        ("land", "sale"): (500, 200_000)}
AREA = {**SHOP_AREA, "residential": (25, 2_000), "office": (15, 10_000), "land": (60, 100_000)}
DOWN = INSTALMENTS + r"|متبقي|دفعة|دفعات|اللي اتدفع|اوفر|أوفر"
SETTLED = r"خالص[ةه]? ?(?:ال)?[أا]?قساط|[أا]قساط ?(?:و\S+ )?خالص|(?:لا يوجد|بدون|من غير|غير متوفر|مفيش) (?:أي )?(?:تقسيط|قسط|[أا]قساط)"
COMPOUND = r"كمبوند|كومباوند|كمباوند|كومبوند|كومبوند|كمبوندات|ريزورت|منتجع|compound|resort"
EXTRA = {"قسم الساحل الشمالى": "الساحل الشمالي", "مدينة الشروق": "الشروق", "قسم مرسى مطروح": "مرسى مطروح", "مركز الفيوم": "الفيوم", "مركز الزقازيق": "الزقازيق", "مركز شبين الكوم": "شبين الكوم",
         "مركز أسيوط": "أسيوط", "مركز بنها": "بنها", "مدينة قنا الجديدة": "قنا الجديدة", "مدينة سوهاج الجديدة": "سوهاج الجديدة", "مركز طنطا": "طنطا", "قسم الغردقة": "الغردقة", "مركز دمنهور": "دمنهور",
         "مركز بلبيس": "بلبيس", "مدينة أسيوط الجديدة": "أسيوط الجديدة", "مدينة الفيوم الجديدة": "الفيوم الجديدة", "مدينة بنى سويف الجديدة": "بني سويف الجديدة", "مركز بنى سويف": "بني سويف",
         "مركز المنيا": "المنيا", "مركز سوهاج": "سوهاج", "مركز أسوان": "أسوان", "مركز قنا": "قنا", "مركز دمياط": "دمياط", "مركز كفر الشيخ": "كفر الشيخ", "مركز زفتى": "زفتى", "مركز ميت غمر": "ميت غمر",
         "الشيخ زايد": "الشيخ زايد", "اللوتس": "القاهرة الجديدة", "القطامية": "القاهرة الجديدة",
         "مركز طلخا": "طلخا", "مركز كفر الزيات": "كفر الزيات", "مركز فايد": "فايد", "مركز فاقوس": "فاقوس", "مركز كفر صقر": "كفر صقر", "قسم جمصة": "جمصة", "أبوتيج": "أبو تيج",
         "امبابة": "إمبابة", "المعصره": "المعصرة", "الوايلي": "العباسية", "حدائق حلوان": "حلوان", "التجمع الثالث": "القاهرة الجديدة", "مستقبل سيتي": "مدينة المستقبل", "قسم فيصل": "السويس",
         "المعادي القديمة": "المعادي", "حدائق المعادي": "المعادي", "ثكنات المعادي": "المعادي", "الحى العاشر بمدينة نصر": "مدينة نصر", "شارع عباس العقاد بمدينة نصر": "مدينة نصر"}
PLACES = {**CITIES, **EXTRA}
# places added on 2027-01-01. Their nine plots are left out: one price per place, nothing to check it against (150,000 a metre in Warraq), and
# cross-validation of land on the training rows got worse with them in all three ways (COD 34.3 to 35.2, 36.1 to 37.3, 54.6 to 55.2)
NO_LAND = {"حدائق القبة", "الزيتون", "المطرية", "المرج", "السلام", "العباسية", "الوايلي", "عزبة النخل", "السيدة زينب", "دار السلام", "المعصره", "البساتين", "المنيل", "امبابة", "بولاق الدكرور",
           "العمرانية", "الوراق", "كرداسة", "الحوامدية", "مركز طلخا", "قسم جمصة", "مركز كفر الزيات", "مركز فايد", "مركز فاقوس", "مركز كفر صقر", "سفاجا", "أبوتيج", "حدائق حلوان"}
# an old advert without a photo cannot be checked against its date; of the 1,774 adverts read below this number only one could be matched to its date
CHECKED_FROM = 49_000
# the opening words of the text name another kind of property: a whole building or a plot listed as a flat, a shop or a home listed as an office
BUILDING = r"(?:بيت|منزل|عمار[ةه])(?: كامل[ةه]?)?(?: \d+ متر| 12 شقة| فاخرة)? ?(?:للبيع|مقسم|مكون من ثلاث|علي ناصيه)|للبيع (?:بيت|منزل|عمار[ةه])|عمار[ةه] كامل[ةه]|[أا]رض للبيع"
OTHER = {"office": r"^(?!.*[إا]دار)(?=.*(?:فيلا كامل|محل للبيع|عمار[ةه] مكون|شق[ةه]))", "commercial": r"شق[ةه]"}
# the site's district names -> the names already used for the same districts in our adverts
SAME = {"الإسكندرية": {"ميامي": "Miami", "سيدى جابر": "Sidi Gaber", "المنتزة": "El Montazah", "الرمل": "Raml Station", "العصافرة": "Asafra", "فلمنج": "Fleming", "فيكتوريا": "Victoria", "المعمورة": "Al Maamoura",
                       "محرم بك": "Moharam Bek", "جاناكليس": "Janaklees", "المندرة": "El Mandara", "كليوباترا": "Cleopatra", "السيوف": "Seyouf", "الحضرة": "Hadara", "سبورتنج": "Sporting", "كامب شيزار": "Camp Chezar",
                       "الأزاريطة": "Azarita", "المنشية": "El Mansheya", "الشاطبى": "El Shatby", "رشدى": "Roushdy", "ستانلى": "Stanley", "جليم": "Glim", "زيزينيا": "Zezenia", "بولكلى": "Bolkly", "سان ستيفانو": "San Stefano",
                       "سابا باشا": "Saba Basha", "أبو قير": "Abu Qir", "باكوس": "Backus", "كينج مريوط": "King Mariout"},
        "الهرم": {"فيصل": "Faisal"}, "القاهرة الجديدة": {"التجمع الخامس الشويفات": "The 5th Settlement"}}
norm = lambda s: re.sub(r"\s+", " ", re.sub("[ىي]", "ي", re.sub("ة", "ه", re.sub("[أإآ]", "ا", str(s))))).strip()
num = lambda s: pd.to_numeric(s.fillna("").str.replace(",", "").str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
grab = lambda s, p: s.str.extract(p)[0]


def finishing(t):
    """What the advert says about finishing; empty when it says nothing or two things."""
    f = set()
    if re.search(r"بدون تشطيب|على (?:ال)?(?:طوب|محار)|طوب أحمر|محارة وحلوق|غير متشطب", t): f.add("none")
    if re.search(r"(?:نص|نصف|3/4|½) ?تشطيب", t): f.add("semi")
    if re.search(r"(?:ا?[لأإا]?لترا|اكسترا|إكسترا|هاي) ?(?:سوبر|لوكس)|ultra", t, re.I): f.add("luxury")
    elif re.search(r"سوبر ?لوكس|تشطيب (?:كامل|لوكس|حديث|جيد|الجهاز|راق)|كاملة التشطيب|متشطب", t): f.add("full")
    return f.pop() if len(f) == 1 else None


def furnished(t):
    if re.search(r"(?:غير|مش|بدون|من غير) ?(?:مفروش|فرش)", t): return "no"
    return "yes" if re.search(r"مفروش|بالفرش", t) else None


def read(src, inbox):
    d = pd.DataFrame([x for x in map(json.loads, Path(src).read_text("utf-8").splitlines()) if "gone" not in x]).drop_duplicates("id")
    n = {"read": len(d)}

    def keep(m, why):
        nonlocal d
        m = m.fillna(False).astype(bool)
        n[why], d = int((~m).sum()), d[m].copy()

    ref = inbox.parent / "reference"
    known = {norm(c): c for c in pd.read_csv(ref / "cities.csv", encoding="utf-8-sig").city}
    old = pd.read_csv(inbox / "aqaryamasr.csv", encoding="utf-8-sig").source_url.str.extract(r"/(\d+)$")[0].astype(int)
    keep(~d.id.isin(old) & ~d.id.isin(WRONG), "already in aqaryamasr.csv")
    d["date"] = d.date.str.replace("/", "-")
    keep(d.date.fillna("") >= FROM, "older than two years or no date")
    w = d.title.fillna("").str.split().str
    d["use"], d["subtype"] = w[0].map(lambda k: KINDS.get(k, (None,))[0]), w[0].map(lambda k: KINDS.get(k, (None, None))[-1])
    land = w[0].eq("أراضي") & w[1].isin(LAND)
    d.loc[land, "use"], d.loc[land, "subtype"] = "land", w[1].map(LAND)[land]
    keep(d.use.notna(), "other types")
    d["deal"] = np.select([d.terms.str.contains("للبيع لا يوجد تقسيط"), d.terms.str.contains("شهرياً")], ["sale", "rent"], "")
    keep(d.deal.ne("") & ~(d.use.eq("land") & d.deal.eq("rent")), "instalments, yearly, daily or open rent")
    gap = (pd.to_datetime(d.date) - pd.to_datetime(d.img)).dt.days.abs()
    keep(~(gap > GAP) & (gap.notna() | (d.id >= CHECKED_FROM)), "photos and publishing date far apart, or cannot be checked")
    d["body"] = d.text.str.split("أكثر ما يميز").str[0].str.replace(r"/storage/\S+", "", regex=True)
    keep(~(d.deal.eq("sale") & d.body.str.replace(SETTLED, " ", regex=True).str.contains(DOWN)), "sale text names instalments or a payment so far")
    keep(~(d.use.eq("residential") & (d.body + d.title).str.contains(COMPOUND, case=False)), "home in a compound")
    keep(~(d.use.eq("land") & d.body.str.contains(r"زراعي|مزرع[ةه]|شقة|فيلا")), "farm land, or a building listed as land")
    opening = grab(d.body, r"الوصف (.{0,90})").fillna("")
    keep(~((d.subtype.isin(["شقة", "دوبلكس"]) & opening.str.contains(BUILDING)) | np.logical_or.reduce([d.use.eq(u) & opening.str.contains(p) for u, p in OTHER.items()])), "text describes another kind of property")
    d["place"] = grab(d.body, r"الموقع (.*?) المساحة").str.strip()
    gov = d.title.str.split().str[-1]
    d["city"] = [known.get(norm(PLACES.get(p, p))) or known.get(norm(re.sub(r"^(?:مركز|قسم|مدينة|مدينه) ", "", str(p)))) or ("الإسكندرية" if g == "الإسكندرية" and p != "برج العرب" else None) for p, g in zip(d.place, gov)]
    n["places"] = d.place[d.city.isna()].value_counts().head(40).to_dict()
    keep(d.city.notna(), "place outside our cities")
    keep(~(d.use.eq("land") & d.place.isin(NO_LAND)), "the only land price of its place")
    d["price"], d["area"] = num(d.price), num(grab(d.body, r"المساحة ([\d.,]+)"))
    d["ppm2"] = d.price / d.area
    said = num(grab(d.body, r"سعر المتر\D{0,12}([\d,]{4,7})"))
    keep(~((d.ppm2 / said - 1).abs() > .1), "text states another price per m2")
    lo, hi, a0, a1 = (pd.Series(x, d.index) for x in zip(*[(*PPM2[u, k], *AREA[u]) for u, k in zip(d.use, d.deal)]))
    keep(d.ppm2.between(lo, hi) & d.area.between(a0, a1), "implausible area or price per m2")
    d = d.sort_values("id", ascending=False)
    keep(~d.assign(p=(np.log(d.price) / 0.02).round()).duplicated(["deal", "use", "city", "area", "p"]), "repeat of the same unit")
    names = pd.read_csv(inbox.parents[2] / "thameen-engine/config/district_names.csv", encoding="utf-8-sig")
    ours = {(r.city, norm(a)): r.district for r in names.itertuples() for a in re.split(r"[|;،/]", str(r.names_ar))}
    ours |= {(c, norm(a)): e for c, m in SAME.items() for a, e in m.items()}
    whole = lambda c, p: re.sub(r"^(?:مركز|قسم|مدينه) ", "", norm(p)) == norm(c)  # the place is the town itself
    d["district"] = [ours.get((c, norm(p)), p) if norm(p) != norm(c) and not whole(c, p) else None for c, p in zip(d.city, d.place)]
    home = d.use.eq("residential")
    f = num(grab(d.body, r"رقم الطابق (\d+)"))
    d["floor"] = f.where(home | d.use.eq("office")).where(f <= 40).fillna(d.body.map(shop_floor).where(~d.use.isin(["land"])))
    rooms, baths = num(grab(d.body, r"عدد الغرف (\d+)")), num(grab(d.body, r"عدد الحمامات (\d+)"))
    d["rooms"], d["baths"] = rooms.where(home & rooms.between(1, 12)), baths.where(home & baths.between(1, 12))
    d["fin"] = d.body.map(finishing).where(d.use.isin(["residential", "office"]))
    d["fur"] = d.body.map(furnished).where(d.use.isin(["residential", "office"]))
    return d, n


if __name__ == "__main__":
    src, inbox = map(Path, sys.argv[1:3])
    inbox = inbox.resolve()
    d, n = read(src, inbox)
    o = pd.DataFrame(dict(source_url="https://aqaryamasr.com/realestate/" + d.id.astype(str), collected_at="2026-12-29", listing_date=d.date, deal_type=d.deal, price_basis="asking", price_egp=d.price,
                          payment_type="cash", use_type=d.use, subtype=d.subtype, area_m2=d.area, rooms=d.rooms, bathrooms=d.baths, floor=d.floor, finishing=d.fin, furnished=d.fur, city=d.city, district=d.district))
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else inbox / "aqaryamasr_all.csv"
    o.to_csv(out, index=False, encoding="utf-8-sig")
    print(*n.items(), sep="\n")
    print("kept", len(o), o[["rooms", "floor", "finishing", "furnished", "district"]].notna().mean().round(2).to_dict())
    print(o.assign(m=o.price_egp / o.area_m2).groupby(["use_type", "deal_type", "subtype"]).m.describe(percentiles=[.05, .5, .95]).round(0).drop(columns=["mean", "std"]).to_string())
