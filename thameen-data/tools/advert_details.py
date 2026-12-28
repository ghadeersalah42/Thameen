"""One-off: check each Kaggle advert against its own words, and take floor, finishing, view and outdoor area from them.

An advert is left out when its own text shows that its price or area is not what the row says:
- the price is a down payment or a price over years (a "cash" row whose text gives a down payment, instalments or an "over");
- the text states a different price, or a different area, from the row's;
- a rent per day; a flat, land or garage listed as an office, shop or factory; a town other than the row's.
The rule reads the advert only. It never looks at a model's estimate, and it applies to training and held-out rows alike.
No title, description, name or contact is written anywhere: only the four attributes.

Run: python advert_details.py RAW INBOX
RAW holds the four archives as downloaded: w/a.zip (waddahali/real-estate-listings), h/a.zip (hassankhaled21/egyptian-real-estate-listings),
m/a.zip (mohammedhassan1112/egypt-property-finder), z/a.zip (zaherelsiddik/egypt-real-estate-prices-compounds-2026).
"""
import re
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = "https://www.kaggle.com/datasets/"
FILES = ("kaggle_property_finder.csv", "kaggle_property_finder_commercial.csv", "kaggle_compounds_2026.csv")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬أإآىة", "0123456789.,اااية")  # one form per letter; the patterns below use the same forms
PLAN = (r"instal?lments?|تقسيط|تقسط|قسط|اقساط|down ?-?payment|\bdp\b|\bd\.p\b|مقدم\b(?! من)|payment plan|over ?price|\bover\s*[:=]|اوفر"
        r"|remaining\s*(?:balance|amount|instal|payment|price|[:=(]|\d)|\brest\s*(?:over|on|in|amount|payment|until|instal|[:=]|\d)"
        r"|متبقي\s*[:(]?\s*(?:عليها\s*|في\s*)?\d|مبلغ المتبقي|باقي\s*(?:[:(]?\s*\d|علي|المبلغ|مبلغ)"
        r"|(?:over|up to|/|علي|حتي)\s*\d+\s*(?:years|yrs|سنوات|سنين|سنه)\b(?!\s*(?:of|in|old|ago|experience))|already paid|\bpaid\s*(?:amount|:)|equal pay|cash discount|خصم كاش")
NO_PLAN = r"(?:بدون|ليس عليها|لا ?يوجد عليها|خالصه|خالص|من غير|\bno|without)\s*(?:اي\s*|any\s*)?(?:اقساط|قسط|تقسيط|اوفر|instal?lments?|over ?price)"
DAILY = r"per (?:day|night)|/ ?(?:day|night)|daily|nightly|يومي|لليله|بالليله|short.?term"
UNIT = r"\s*(?:m2|m²|sqm|sq\.? ?m|square met\w+|sq|meters?|metres?|mtr|m|متر|م2|م²|م)(?![a-z0-9ا-ي])"
AREAS = (re.compile(rf"(\d{{2,5}}(?:\.\d+)?){UNIT}"),
         re.compile(r"(?:area|bua|built.?up(?: area)?|size|مساحة|مساحه|المساحة|المساحه)\s*(?:of|is|:|-|=|–)*\s*(\d{2,5}(?:\.\d+)?)"))
STREET = re.compile(r'(?:frontage|facade|outdoor|واجهه|واجهة)[^\d\n]{0,8}\d{1,3}\s*(?:sqm|m2|m|م|متر)?|\d{1,3}\s*(?:m|meters?|م|متر)\s*(?:frontage|facade|advertising|outdoor|from|واجهه|واجهة)|' r"(?:شارع|بشارع|street|road)[^\d\n]{0,12}\d{1,3}\s*(?:m|م|متر|meters?)\b|\b\d{1,3}\s*(?:m|meters?)\s+(?:wide\s+)?(?:street|road)")  # a frontage, a distance or a street's width is not the area
OUTDOOR = re.compile(rf"(?:garden|roof|جاردن|حديقه|حديقة|جنينه|روف)[^\d\n]{{0,15}}(\d{{2,4}})(?:{UNIT})?|(\d{{2,4}}){UNIT}[^\d\n+&,،/-]{{0,6}}(?:private )?(?:garden|roof|جاردن|حديقه|حديقة|روف)")
FLOOR = re.compile(r"\b(ground|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d{1,2})(?:st|nd|rd|th)?[ -]floor|\bfloor\s*(?:no\.?|number)?\s*[:\-]?\s*(ground|first|second|third|fourth|fifth|\d{1,2})\b"
                   r"|(?:الدور|دور)\s*[:\-]?\s*(ال\w+|ارضي|اول|ثاني|تاني|ثالث|رابع|خامس|\d{1,2})")
WORDS = {w: i for i, g in enumerate(("ground الارضي ارضي", "first الاول اول", "second الثاني ثاني التاني تاني", "third الثالث ثالث التالت", "fourth الرابع رابع", "fifth الخامس خامس",
                                     "sixth السادس", "seventh السابع", "eighth الثامن", "ninth التاسع", "tenth العاشر")) for w in g.split()}
FINISH = (("none", r"core ?(?:&|and)? ?shell|red brick|طوب احمر|علي المحاره"), ("semi", r"semi.?finish|half.?finish|نصف تشطيب|نص تشطيب|unfinished|not finished|بدون تشطيب"),
          ("luxury", r"ultra super|ultra.?lux|الترا|high.?end"), ("full", r"super lux|سوبر لوكس|fully.?finish|full.?finish|\bfinished\b|متشطب|تشطيب كامل|كامل التشطيب"))
VIEWS = (("water", r"(?:sea|nile|lake|lagoon|water|river) view|view of (?:the )?(?:sea|nile|lake|water)|علي النيل|(?:sea|beach).?front|direct on (?:the )?(?:sea|beach|lake|lagoon)|علي البحر"),
         ("garden", r"(?:garden|landscape|greenery|green|park) view|view (?:of )?(?:the )?(?:garden|landscape|greenery|park)|فيو جاردن|لاند ?سكيب"),
         ("main_road", r"main (?:street|road|st\b)|شارع رئيسي|علي الشارع الرئيسي"))
KIND = {"office": r"\boffice|administrative|\badmin\b|اداري|مكتب|مقر", "shop": r"\bshop|retail|store\b|showroom|commercial (?:space|unit|shop)|محل|تجاري|معرض|pharmacy|صيدلي",
        "clinic": r"clinic|medical|عياد|طبي", "home": r"apartment|\bflat|\bvilla|شقه|شقة|فيلا|duplex|penthouse|chalet|شاليه|bedroom", "land": r"\bland\b|\bplot|ارض\b(?! الجولف)|اراضي",
        "factory": r"factor|warehouse|مصنع|مصانع|مخزن|مخازن|هنجر|hangar|industrial|storage", "building": r"building|مبني|عماره|hospital|school|hotel|فندق|مستشفي",
        "garage": r"garage|جراج|parking", "basement": r"basement|بدروم|underground", "part": r"partition|kiosk|كشك|booth|desk|cowork|co-work|shared office"}
OWN = {"office": ("office", "clinic"), "commercial": ("shop",), "industrial": ("factory",)}  # a word that confirms the row's use
NEVER = {"office": ("land", "garage", "building", "part"), "commercial": ("land", "garage", "building", "factory", "part"), "industrial": ("land", "garage", "basement")}


def read(raw):
    """source_url, text, amenities and payment method of every advert, in memory only."""
    get = lambda d, f: pd.read_csv(zipfile.ZipFile(raw / d / "a.zip").open(f), low_memory=False)
    w, h = get("w", "propertyfinder.csv").dropna(subset=["listing_id"]), get("h", "egypt_real_estate_listings.csv")
    m, z = pd.concat([get("m", f"processed/commercial_{k}.csv") for k in ("buy", "rent")]), get("z", "egypt_real_estate_all_15k.csv")
    out = pd.concat([
        pd.DataFrame(dict(source_url=BASE + "waddahali/real-estate-listings#" + w.internal_id.astype("int64").astype(str), text=w.title.fillna("") + " \n " + w.description.fillna(""), amenities=w.amenities, pay=w.payment_method)),
        pd.DataFrame(dict(source_url=BASE + "hassankhaled21/egyptian-real-estate-listings#" + h.url.str.extract(r"-(\d+)\.html")[0].astype(str), text=h.description.fillna(""), pay=h.payment_method)),
        pd.DataFrame(dict(source_url=BASE + "mohammedhassan1112/egypt-property-finder#" + m.id.astype(str), text=m.title.fillna(""))),
        pd.DataFrame(dict(source_url=BASE + "zaherelsiddik/egypt-real-estate-prices-compounds-2026#" + z.listingId, text=z.title.fillna(""), amenities=z.amenities))], ignore_index=True)
    return out.drop_duplicates("source_url")


def judge(r):
    """(reason to leave the advert out or None, floor, finishing, view, outdoor area)"""
    s = re.sub(r"(?<=\d),(?=\d{3})|(?<=\b\d{2})\.(?=000\b)", "", r.text.lower().translate(DIGITS))  # 12,000 and 12.000
    has = lambda p: re.search(p, s) is not None
    said = [float(x) for p in AREAS for x in p.findall(STREET.sub(" ", s))]
    why, sale, home = None, r.deal_type == "sale", r.use_type == "residential"
    if sale and r.payment_type != "installments" and (re.search(PLAN, re.sub(NO_PLAN, " ", s)) or "installments" in str(r.pay).lower()):
        why = "price over years or a down payment"
    elif not sale and has(DAILY):
        why = "rent per day"
    elif said and not any(abs(x / r.area_m2 - 1) <= 0.03 for x in (*said, sum(said))) and not (re.search(r"start|from \d|up ?to|تبدا|يبدا|من \d+ ?(?:ل|الي|حتي)", s) and r.area_m2 >= min(said)):
        why = "text states another area"
    elif home and sale:
        big = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        big = [x for x in big if 250_000 <= x < 5e8] + [float(x) * 1e6 for x in re.findall(r"(\d{1,3}(?:\.\d+)?)\s*(?:million|mln|مليون)", s)]  # above 5e8: phone numbers
        if big and not any(abs(x / r.price_egp - 1) < 0.02 for x in big):
            why = "text states another price"
    if not home and why is None:
        k = {n for n, p in KIND.items() if has(p)}
        if r.use_type == "industrial" and has(r"\bstore\b|تخزين|بيزمنت.{0,20}مخزن"):  # "store" in an industrial row is a store room
            k = k - {"shop"} | {"factory"}
        if k & set(OWN[r.use_type]) and not has(r"^\W*(?:\w+\W+){0,2}(?:building|garage|parking|جراج|مبني)|(?:building|garage|مبني) (?:for|of|\d|كامل)|(?:whole|entire) building"):
            k -= {"building", "garage", "basement"}  # an office in a building, a shop with parking, a store room in a basement
        if k & set(NEVER[r.use_type]) - ({"building"} if r.use_type == "industrial" and "factory" in k else set()) or (k & {"home", "shop", "office", "factory", "clinic"} and not k & set(OWN[r.use_type])):
            why = "title names another kind of property"
    if why is None and (has(r"sadat city|مدينة السادات") and r.city != "السادات" or has(r"new capital|العاصمه الاداريه|العاصمة الادارية") and r.city != "العاصمة الإدارية الجديدة" and not home):
        why = "title names another town"
    f = FLOOR.search(s)
    f = next((x for x in f.groups() if x), None) if f else None
    floor = WORDS.get(f, float(f) if f and f.isdigit() and int(f) <= 40 else np.nan)
    pick = lambda table: next((k for k, p in table if has(p)), None)
    o = OUTDOOR.search(s)
    o = float(next(x for x in o.groups() if x)) if o else np.nan
    view = "water" if "View of Water" in str(r.amenities) else pick(VIEWS)
    return why, floor, pick(FINISH), view, o if 10 <= o <= 3000 and o != r.area_m2 else np.nan


if __name__ == "__main__":
    raw, inbox = map(Path, sys.argv[1:3])
    text = read(raw)
    for name in FILES:
        d = pd.read_csv(inbox / name, encoding="utf-8-sig", low_memory=False)
        x = d.merge(text, on="source_url", how="left")
        assert len(x) == len(d) and x.text.notna().all(), f"{name}: adverts without their original"
        parts = joblib.Parallel(n_jobs=4)(joblib.delayed(lambda p: [judge(r) for r in p.itertuples()])(p) for p in (x.iloc[i::16] for i in range(16)))
        rows = [None] * len(x)
        for i, p in enumerate(parts):
            rows[i::16] = p
        why, floor, finish, view, outdoor = map(list, zip(*rows))
        d["floor"], d["outdoor_area_m2"] = floor, outdoor
        for c, v in (("finishing", finish), ("view", view)):
            d[c] = (d[c] if c in d else pd.Series(None, d.index, dtype=object)).fillna(pd.Series(v, d.index, dtype=object))
        why = pd.Series(why, d.index, dtype=object)
        print(name, len(d), "->", int(why.isna().sum()), why.value_counts().to_dict(), d[why.isna()][["floor", "finishing", "view", "outdoor_area_m2"]].notna().mean().round(2).to_dict())
        d[why.isna()].to_csv(inbox / name, index=False, encoding="utf-8-sig")
