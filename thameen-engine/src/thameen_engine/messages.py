"""Arabic for what the engine says when it refuses an input, and names typed another way than the data writes them."""
import functools
import re

import pandas as pd

from .config import ROOT

FIELD_AR = {"use_type": "نوع العقار", "deal_type": "نوع العملية", "city": "المدينة", "governorate": "المحافظة", "district": "الحي", "compound": "الكمبوند", "street": "الشارع", "area_m2": "المساحة",
            "rooms": "عدد الغرف", "bathrooms": "عدد الحمامات", "floor": "الدور", "total_floors": "عدد الأدوار", "year_built": "سنة البناء", "building_age": "عمر المبنى", "finishing": "التشطيب",
            "view": "الإطلالة", "furnished": "الفرش", "star_rating": "عدد نجوم الفندق", "lat": "خط العرض", "lon": "خط الطول", "outdoor_area_m2": "المساحة الخارجية", "annual_rent": "الإيجار السنوي",
            "elevator": "المصعد", "structural_condition": "الحالة الإنشائية", "utilities": "المرافق", "features": "عناصر التميز", "subtype": "نوع الوحدة أو النشاط", "assumptions": "الافتراضات",
            "known_sales": "البيعات المعروفة", "price": "السعر", "date": "التاريخ", "level": "مستوى المنطقة"}
_f = lambda k: FIELD_AR.get(k, k)
_RULES = [(r"unknown fields: (.+)", lambda m: f"حقول غير معروفة: {m[1]}"),
          (r"known_sales (\d+): (.+)", lambda m: f"البيعة رقم {m[1]}: {arabic(m[2])}"),
          (r"(\w+) must be a number", lambda m: f"{_f(m[1])} لازم يكون رقم"),
          (r"(\w+) is out of range", lambda m: f"{_f(m[1])}: القيمة المكتوبة غير منطقية"),
          (r"(\w+) is required", lambda m: f"{_f(m[1])} مطلوب"),
          (r"(\w+) must be text", lambda m: f"{_f(m[1])} لازم يكون نص"),
          (r"(\w+) must be true or false", lambda m: f"{_f(m[1])}: الإجابة نعم أو لا بس"),
          (r"(\w+) must be (?:one of|a list of) .+", lambda m: f"{_f(m[1])}: اختار من القايمة"),
          (r"lat and lon go together", lambda m: "خط العرض وخط الطول لازم يتكتبوا مع بعض"),
          (r"star_rating is a whole number.+", lambda m: "عدد النجوم رقم صحيح من 1 لـ 5، وللفنادق بس"),
          (r"known_sales is for land only", lambda m: "البيعات المعروفة للأراضي بس"),
          (r"known_sales must be a list of up to (\d+) sales", lambda m: f"البيعات المعروفة قايمة لحد {m[1]} بيعات"),
          (r"price, area_m2 and date are required, and nothing else", lambda m: "المطلوب السعر والمساحة والتاريخ بس، من غير أي بيانات تانية"),
          (r"date must be YYYY-MM-DD", lambda m: "التاريخ لازم يتكتب كده: 2026-10-01"),
          (r"the sale must be within the last (\d+) days", lambda m: f"البيعة لازم تكون في آخر {m[1]} يوم"),
          (r"([\d,.-]+) per m2 is not a plausible land price.+", lambda m: f"{m[1]} جنيه للمتر سعر غير منطقي للأرض. اكتب السعر الكلي بالجنيه"),
          (r"known_sales: the same sale is entered twice", lambda m: "نفس البيعة مكتوبة مرتين"),
          (r"the income approach does not cover this use type", lambda m: "أسلوب الدخل مش متاح للنوع ده، فما ينفعش تكتب إيجار سنوي"),
          (r"(.+) is in (.+), not (.+)", lambda m: f"{m[1]} في محافظة {m[2]}، مش {m[3]}"),
          (r"assumptions must be an object|the property must be an object", lambda m: "شكل البيانات المبعوتة غير صحيح"),
          (r"city is not in cities.csv", lambda m: "المدينة مش في القايمة")]


def arabic(text):
    for pattern, f in _RULES:
        m = re.fullmatch(pattern, text, re.S)
        if m:
            return f(m)
    return "فيه قيمة غير صحيحة في البيانات. راجع الافتراضات والحقول المكتوبة"


GOVERNORATES_EN = {"cairo": "القاهرة", "giza": "الجيزة", "alexandria": "الإسكندرية", "qalyubia": "القليوبية", "sharqia": "الشرقية", "dakahlia": "الدقهلية", "gharbia": "الغربية", "monufia": "المنوفية",
                   "menoufia": "المنوفية", "beheira": "البحيرة", "kafr el sheikh": "كفر الشيخ", "damietta": "دمياط", "port said": "بورسعيد", "ismailia": "الإسماعيلية", "suez": "السويس", "faiyum": "الفيوم",
                   "fayoum": "الفيوم", "beni suef": "بني سويف", "minya": "المنيا", "asyut": "أسيوط", "assiut": "أسيوط", "sohag": "سوهاج", "qena": "قنا", "luxor": "الأقصر", "aswan": "أسوان", "red sea": "البحر الأحمر",
                   "new valley": "الوادي الجديد", "matrouh": "مطروح", "north sinai": "شمال سيناء", "south sinai": "جنوب سيناء"}

# the same kind of unit in English or in other common words -> the word the adverts use
SUBTYPES = {"residential": {"apartment": "شقة", "flat": "شقة", "villa": "فيلا", "chalet": "شاليه", "townhouse": "تاون هاوس", "town house": "تاون هاوس", "twin house": "توين هاوس", "twinhouse": "توين هاوس",
                            "duplex": "دوبلكس", "penthouse": "بنتهاوس", "roof": "روف", "شقه": "شقة", "شقة سكنية": "شقة", "فيلا مستقلة": "فيلا", "studio": "شقة", "استوديو": "شقة", "ستوديو": "شقة"},
            "commercial": {"shop": "محل", "retail": "محل", "محل تجاري": "محل", "restaurant": "مطعم", "cafe": "كافيه", "showroom": "معارض", "معرض": "معارض"},
            "office": {"office": "مكتب إداري", "مكتب": "مكتب إداري", "clinic": "عيادة", "medical center": "مركز طبي"},
            "industrial": {"factory": "مصنع", "warehouse": "مخزن", "مخازن": "مخزن", "workshop": "ورشة"}}


@functools.lru_cache(maxsize=1)
def district_names():
    """{(city, name as typed): name in the adverts} and {(city, name in the adverts): Arabic name}."""
    from .data import places
    places()
    from thameen_data.places import normalize
    t = pd.read_csv(ROOT / "config/district_names.csv", encoding="utf-8-sig")
    typed, shown = {}, {}
    for r in t.itertuples():
        names = r.names_ar.split(";")
        shown[r.city, r.district] = names[0]
        for n in names:
            typed[r.city, normalize(n)] = r.district
    return typed, shown
