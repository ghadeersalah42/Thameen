"""Paths, constants and display names."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.getenv("THAMEEN_DATA_ROOT", ROOT.parent / "thameen-data"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_ROOT / 'data/processed/thameen.db').as_posix()}")
MODELS = Path(os.getenv("THAMEEN_MODELS", ROOT / "models"))
LOGS = ROOT / "logs"

USE_TYPES = ("residential", "commercial", "office", "industrial", "hotel", "land")
DEAL_TYPES = ("sale", "rent")
MIN_COMPARABLES = 3
MIN_REAL_ROWS = 60       # fewer real rows than this: no real model for that use and deal type
TARGET_COVERAGE = 0.80
NEIGHBOUR_KM = 40        # zones whose centres are closer than this are neighbours
H3_RES = 8

# activity named in the land notice -> pattern in `subtype`
ACTIVITIES = {
    "commercial": "تجاري|محل|صيدلية", "admin": "إداري|مكتب", "housing": "سكني|عمراني|شقة|دوبلكس|فيلا", "medical": "طبي|عيادة",
    "education": "تعليمي|معهد", "nursery": "حضانة", "storage": "مخازن|مخزن|لوجستي", "fuel": "وقود", "showroom": "معارض",
    "leisure": "ترفيه|ناد|مناسبات", "staff_housing": "سكن العاملين", "hotel": "فندق", "industrial": "صناعي|مصنع|ورشة|هندسية"}

FINISHING = {"none": 0, "semi": 1, "full": 2, "luxury": 3}
FURNISHED = {"no": 0, "partly": 1, "yes": 2}
VIEW = {"street": 0, "main_road": 1, "garden": 2, "water": 3}
BASIS = {"asking": 0, "gov_offer": 1, "realized": 2}

# planned new cities without "الجديدة" in their names: built to one kind of plan, so they may be compared across governorates
NEW_CITIES = ("العاشر من رمضان", "السادات", "بدر", "الشروق", "العبور", "6 أكتوبر", "الشيخ زايد", "15 مايو", "مدينتي", "حدائق العاشر", "حدائق أكتوبر", "حدائق العاصمة", "مدينة المستقبل")

OWN_WEIGHT = 1.0  # an old district's own n prices move the model's level by n / (n + OWN_WEIGHT); chosen on training rows (2 Jan 2027, README)
MIN_SIMILAR = 5  # adverts of the same city, type and size needed to set the price level of a question that names no district
# A detail stated by fewer adverts than this is left out of the model: from a handful of adverts it learns who states it, not what it is worth
MIN_STATED = 0.05

# Models that also read the prices of the other markets nearby. Shops and industrial units do not: their cross-validated gain could not be told from chance (29 Dec 2026)
USE_NEARBY = ("residential_sale", "residential_rent", "office_sale", "office_rent", "land_sale")

# feature -> (Arabic, English)
LABELS = {
    "log_area": ("المساحة", "Area"), "rooms": ("عدد الغرف", "Rooms"), "floor": ("الدور", "Floor"),
    "finishing": ("التشطيب", "Finishing"), "view": ("الإطلالة", "View"), "building_age": ("عمر المبنى", "Building age"),
    "outdoor": ("المساحة الخارجية", "Outdoor area"),
    "price_basis": ("نوع السعر", "Price basis"), "days": ("تاريخ العرض", "Date of the offer"),
    "zone_level": ("مستوى أسعار المنطقة", "Price level of the area"),
    "district_level": ("مستوى أسعار الحي", "Price level of the district"),
    "compound_level": ("مستوى أسعار الكمبوند", "Price level of the compound"),
    "bathrooms": ("عدد الحمامات", "Bathrooms"), "furnished": ("الفرش", "Furnishing"),
    "zone_30d": ("أسعار المنطقة آخر 30 يوم", "Area prices, last 30 days"),
    "activity_level": ("مستوى أسعار النشاط", "Price level of the activity"),
    "lat": ("الموقع الجغرافي", "Geographic location"), "lon": ("الموقع الجغرافي", "Geographic location"),
    "km_cairo": ("البعد عن وسط القاهرة", "Distance to central Cairo"), "density": ("الكثافة السكانية", "Population density"),
    "km_metro": ("القرب من المترو", "Distance to metro"), "km_main_road": ("القرب من طريق رئيسي", "Distance to a main road"),
    "km_school": ("القرب من المدارس", "Distance to schools"), "km_hospital": ("القرب من المستشفيات", "Distance to hospitals"),
    "km_university": ("القرب من الجامعات", "Distance to universities"), "km_mall": ("القرب من المولات", "Distance to malls"),
    "km_park": ("القرب من الحدائق", "Distance to parks"),
    "km_industrial_area": ("القرب من منطقة صناعية", "Distance to an industrial area"), "km_coast": ("القرب من الساحل", "Distance to the coast"),
    "act_commercial": ("النشاط التجاري", "Commercial activity"), "act_admin": ("النشاط الإداري", "Office activity"),
    "act_housing": ("النشاط السكني", "Housing activity"), "act_medical": ("النشاط الطبي", "Medical activity"),
    "act_education": ("النشاط التعليمي", "Educational activity"), "act_nursery": ("نشاط الحضانات", "Nursery activity"),
    "act_storage": ("نشاط المخازن", "Storage activity"), "act_fuel": ("محطات الوقود", "Fuel station activity"),
    "act_showroom": ("نشاط المعارض", "Showroom activity"), "act_leisure": ("النشاط الترفيهي", "Leisure activity"),
    "act_staff_housing": ("سكن العاملين", "Staff housing"), "act_hotel": ("النشاط الفندقي", "Hotel activity"),
    "act_industrial": ("النشاط الصناعي", "Industrial activity"),
    **{f"near_{n}{u}_{d}": ("أسعار أنواع العقارات التانية حواليه", "Prices of other kinds of property nearby") for n in ("", "n_") for u in ("residential", "office", "commercial") for d in ("sale", "rent")}}
USE_NAMES = {"residential": ("سكني", "Residential"), "commercial": ("تجاري", "Commercial"), "office": ("إداري", "Office"),
             "industrial": ("صناعي", "Industrial"), "hotel": ("فندقي", "Hotel"), "land": ("أرض", "Land")}
DEAL_NAMES = {"sale": ("القيمة السوقية", "Market value"), "rent": ("القيمة الإيجارية الشهرية", "Monthly rental value")}
