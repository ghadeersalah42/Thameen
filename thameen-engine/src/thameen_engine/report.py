"""Fixed-template reports in Arabic and English, and the check that every figure came from the engine."""
import re

from .config import DEAL_NAMES, USE_NAMES

BASES = {"asking": ("سعر إعلان", "asking price"), "gov_offer": ("طرح حكومي", "government offer"), "realized": ("سعر مزاد أو عقد", "auction or contract"),
         "market_avg": ("متوسط منشور", "published average"), "appraiser": ("بيعة أدخلها المقيّم", "sale entered by the appraiser")}

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
PARAMS = {"cap_rate": ("معدل الرسملة", "Capitalisation rate"), "vacancy": ("نسبة الشواغر", "Vacancy"), "expense_ratio": ("نسبة المصروفات", "Expense ratio"),
          "adr": ("متوسط سعر الليلة", "Average nightly rate"), "occupancy": ("نسبة الإشغال", "Occupancy")}


def numbers(text):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", str(text).translate(_DIGITS))
    return {round(float(x), 4) for x in re.findall(r"\d+(?:\.\d+)?", t)}


def grounded(draft, facts):
    """(True, []) when every number in the draft also appears in the facts."""
    extra = sorted(numbers(draft) - numbers(facts))
    return not extra, extra


def _n(v):
    return f"{v:,.0f}"


def _place(c):
    return c.get("compound") or c["district"]


def template_report(r, lang="ar"):
    i, ar = (0 if lang == "ar" else 1), lang == "ar"
    T = lambda a, e: a if ar else e
    L = [T("تقرير تقييم استرشادي", "Indicative valuation report"), "",
         T(f"العقار: {USE_NAMES[r['use_type']][0]}، {r['city']}{'، ' + r['compound'] if r.get('compound') else ''}، {r['area_m2']:,g} م²", f"Property: {USE_NAMES[r['use_type']][1]}, {r['city']}{', ' + r['compound'] if r.get('compound') else ''}, {r['area_m2']:,g} m²"),
         T(f"تاريخ التقدير: {r['valued_at']}", f"Valued on: {r['valued_at']}")]
    if r["data_basis"] == "synthetic":
        L += ["", T("تنبيه: هذه الأرقام من بيانات تجريبية لاختبار النظام، وليست قيمة سوقية.", "Warning: these figures come from synthetic test data and are not market values.")]
    if r["status"] != "ok":
        L += ["", T("لا يوجد تقدير.", "No estimate."), *(f"- {x[lang]}" for x in r["reasons"])]
    else:
        L += ["", f"{DEAL_NAMES[r['deal_type']][i]}:",
              T(f"- المتوقع: {_n(r['value_mid'])} جنيه", f"- Expected: EGP {_n(r['value_mid'])}"),
              T(f"- الأدنى: {_n(r['value_low'])} جنيه", f"- Low: EGP {_n(r['value_low'])}"),
              T(f"- الأعلى: {_n(r['value_high'])} جنيه", f"- High: EGP {_n(r['value_high'])}"),
              T(f"- سعر المتر: {_n(r['price_per_m2'])} جنيه", f"- Price per m²: EGP {_n(r['price_per_m2'])}"),
              "", T("درجة الموثوقية: ", "Confidence: ") + r["confidence"]["label"][lang], *(f"- {x[lang]}" for x in r["confidence"]["reasons"])]
        if r["top_factors"]:
            L += ["", T("أهم العوامل:", "Main factors:"), *(f"- {f['name'][lang]}: {f['effect_pct']:+.1f}%" for f in r["top_factors"])]
        if r["assumptions"]:
            L += ["", T("الافتراضات:", "Assumptions:")]
            for k, a in r["assumptions"].items():
                v = lambda x: f"{100 * x:.1f}%" if a["unit"] == "ratio" else T(f"{_n(x)} جنيه", f"EGP {_n(x)}")
                src = a["source_url"] or {"appraiser": T("حددها المقيّم", "set by the appraiser"), "own_data": T("محسوب من الإعلانات المستخدمة في المشروع", "measured from the project's own adverts")}.get(a["status"], T("افتراض من الفريق، يحتاج مراجعة", "team assumption, needs review"))
                L.append(f"- {PARAMS[k][i]}: {v(a['mid'])} ({v(a['low'])} – {v(a['high'])}). {src}")
    if r["comparables"]:
        L += ["", T("حالات المثل:", "Comparables:")]
        for c in r["comparables"]:
            L.append(T(f"- {c['city']}{'، ' + _place(c) if _place(c) else ''}: {c['area_m2']:,g} م²، {_n(c['price_per_m2'])} جنيه للمتر، {c['date']}",
                       f"- {c['city']}{', ' + _place(c) if _place(c) else ''}: {c['area_m2']:,g} m², EGP {_n(c['price_per_m2'])} per m², {c['date']}") + f". {c['source_url']}")
    if r["market_reference"]:
        L += ["", T("أسعار متر منشورة للمراجعة:", "Published prices per m², for reference:")]
        for m in r["market_reference"]:
            rng = " – ".join(_n(x) for x in dict.fromkeys((m["ppm2_min"], m["ppm2_max"])) if x is not None)
            L.append(f"- {rng} ({BASES[m['price_basis']][i]}{T('،', ',')} {m['date']}). {m['source_url']}")
    L += ["", T(f"إصدار الموديل: {r['model_version']}", f"Model version: {r['model_version']}")]
    if r["data_as_of"]:
        L.append(T(f"آخر بيانات مستخدمة: {r['data_as_of']}", f"Latest data used: {r['data_as_of']}"))
    return "\n".join(L + ["", r["disclaimer"][lang]])


METHODS = {"hedonic_model": ("موديل على أسعار حقيقية", "model on real prices"), "income": ("طريقة الدخل", "income approach"),
           "published_prices": ("أسعار ومتوسطات منشورة", "published prices and averages"), "yield": ("مشتقة بمعدل العائد", "derived through the yield")}


LEVELS = {"high": ("عالية", "high"), "medium": ("متوسطة", "medium"), "low": ("منخفضة", "low")}
_ADVICE = re.compile(r"نصح|نوصي|يوصى|يفضل|يُفضل|فرصة|استثمار|مضمون|\b(?:advise|recommend|should|opportunit|invest|guarantee)", re.I)


def appraisal_summary(r, lang="ar"):
    """Three plain sentences: the property, then each value with its range and reliability."""
    i, ar, p = (0 if lang == "ar" else 1), lang == "ar", r["property"]
    use, sub = USE_NAMES[p["use_type"]][i], p["subtype"]
    what = (f"{use} ({sub})" if p["use_type"] == "land" else sub) if sub and ar else use
    L = [f"العقار {what} في {p['city']}، ومساحته {p['area_m2']:,g} متر مربع." if ar else f"The property is {what} in {p['city']}, with an area of {p['area_m2']:,g} square metres."]
    for key, name in (("market_value", ("القيمة السوقية", "market value")), ("rental_value", ("القيمة الإيجارية السنوية", "yearly rental value"))):
        v = r[key]
        if v["value_mid"] is None:
            L.append(f"لا يوجد تقدير {name[0].replace('ال', 'لل', 1)}، لأن البيانات غير كافية." if ar else f"There is no estimate of the {name[1]}, because the data is not sufficient.")
            continue
        mid, low, high, level = _n(v["value_mid"]), _n(v["value_low"]), _n(v["value_high"]), LEVELS[v["confidence"]["level"]][i]
        L.append(f"{name[0]} المقدّرة {mid} جنيه، والنطاق من {low} إلى {high} جنيه، ودرجة الموثوقية {level}." if ar else
                 f"The estimated {name[1]} is EGP {mid}, within a range of {low} to {high}, and the reliability is {level}.")
    return " ".join(L)


def faithful_summary(draft, facts, lang="ar", keep=()):
    """Why a rewritten summary is refused, or None when it says what the facts say.

    keep: words that must stay, such as the city and the kind of property.
    The figures must come in the same order, so no value can be swapped with another or left out.
    """
    seq = lambda t: [float(x) for x in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", t.translate(_DIGITS)))]
    if seq(draft) != seq(facts):
        return "figures"
    if any(w.lower() not in draft.lower() for w in keep):
        return "property"
    letters = lambda t: {c for c in t if c.isalpha()}
    if any(not ("\u0600" <= c <= "\u06ff" if lang == "ar" else c.isascii()) for c in letters(draft) - letters(facts)):
        return "language"
    levels = lambda t: re.findall(r"منخفض|متوسط|عالي" if lang == "ar" else r"\b(?:low|medium|high)\b", t.lower())
    if levels(draft) != levels(facts):
        return "reliability"
    names = lambda t: re.findall(r"سوقي|يجاري|سنوي|شهري" if lang == "ar" else r"market|rental|yearly|monthly", t.lower().replace("annual", "yearly"))
    if names(draft) != names(facts):
        return "value names"
    if _ADVICE.search(draft) or len(draft) > 1.3 * len(facts) or "\n" in draft.strip():
        return "added text"


def appraisal_report(r, lang="ar", summary=None):
    """Report on Service.appraise(): both values, each with its factors, sources, date and confidence."""
    i, ar = (0 if lang == "ar" else 1), lang == "ar"
    T = lambda a, e: a if ar else e
    p = r["property"]
    place = [x for x in (p["governorate"], p["city"], p["district"], p["compound"], p["street"]) if x]
    L = [T("تقرير تقييم استرشادي", "Indicative valuation report"), "",
         T(f"العقار: {USE_NAMES[p['use_type']][0]}، {'، '.join(place)}، {p['area_m2']:,g} م²", f"Property: {USE_NAMES[p['use_type']][1]}, {', '.join(place)}, {p['area_m2']:,g} m²"),
         T(f"تاريخ التقدير: {r['valued_at']}", f"Valued on: {r['valued_at']}")]
    if r["location"]["nearest_km"]:
        names = {"metro": ("المترو", "metro"), "main_road": ("طريق رئيسي", "main road"), "school": ("مدرسة", "school"), "hospital": ("مستشفى", "hospital"), "university": ("جامعة", "university"), "mall": ("مول", "mall"), "park": ("حديقة", "park"),
                 "industrial_area": ("منطقة صناعية", "industrial area")}
        L.append(T("أقرب الخدمات (كم): ", "Nearest services (km): ") + T("، ", ", ").join(f"{names[k][i]} {v:g}" for k, v in r["location"]["nearest_km"].items()))
    L += ["", T("== الملخص ==", "== Summary =="), summary or appraisal_summary(r, lang)]
    for key, title in (("market_value", ("القيمة السوقية", "Market value")), ("rental_value", ("القيمة الإيجارية السنوية", "Yearly rental value"))):
        v = r[key]
        L += ["", f"== {title[i]} =="]
        if v["status"] != "ok":
            L += [T("لا يوجد تقدير.", "No estimate."), *(f"- {x[lang]}" for x in v["reasons"])]
            continue
        if v["data_basis"] == "synthetic":
            L.append(T("تنبيه: هذه الأرقام من بيانات تجريبية لاختبار النظام، وليست قيمة سوقية.", "Warning: these figures come from synthetic test data and are not market values."))
        money = lambda x: T(f"{_n(x)} جنيه", f"EGP {_n(x)}")
        L += [T("المتوقع: ", "Expected: ") + money(v["value_mid"]), T("النطاق: ", "Range: ") + f"{money(v['value_low'])} – {money(v['value_high'])}",
              T("سعر المتر: ", "Price per m²: ") + money(v["price_per_m2"])]
        if v["monthly"]:
            L.append(T("ما يعادل شهريًا: ", "Per month: ") + money(v["monthly"]["value_mid"]))
        L += [T("الطريقة: ", "Method: ") + METHODS[v["method"]][i], T("آخر بيانات: ", "Latest data: ") + str(v["data_as_of"]),
              T("الموثوقية: ", "Confidence: ") + v["confidence"]["label"][lang], *(f"- {x[lang]}" for x in v["confidence"]["reasons"])]
        L += [T("أهم العوامل:", "Main factors:")]
        for f in v["top_factors"]:
            size = f"{f['effect_pct']:+.1f}%" if f["effect_pct"] is not None else f"{f['range_pct'][0]:+.1f}% / {f['range_pct'][1]:+.1f}%" if f["range_pct"] else ""
            L.append(f"- {f['name'][lang]}" + (f": {size}" if size else ""))
        for c in v["comparables"]:
            L.append(T("- حالة مثل: ", "- Comparable: ") + f"{c['city']}{T('، ', ', ') + _place(c) if _place(c) else ''}, {c['area_m2']:,g} {T('م²', 'm²')}, {money(c['price_per_m2'])}/{T('م²', 'm²')}, {c['date']}")
        if v["method"] == "published_prices":
            for x in v["published_prices"]:
                rng = " – ".join(_n(y) for y in dict.fromkeys((x["price_per_m2_min"], x["price_per_m2_max"])))
                L.append(T("- سعر مستخدم: ", "- Price used: ") + f"{x['city']}{T('، ', ', ') + x['note'] if x['note'] else ''}: {rng} {T('جنيه للمتر', 'EGP per m²')}, {BASES[x['price_basis']][i]}, {x['date']}")
        if v["assumptions"]:
            L.append(T("الافتراضات:", "Assumptions:"))
            for k, x in v["assumptions"].items():
                f = lambda y: f"{100 * y:.1f}%" if x["unit"] == "ratio" else money(y)
                src = x["source_url"] or {"appraiser": T("حددها المقيّم", "set by the appraiser"), "own_data": T("محسوب من الإعلانات المستخدمة في المشروع", "measured from the project's own adverts")}.get(x["status"], T("افتراض من الفريق، يحتاج مراجعة", "team assumption, needs review"))
                L.append(f"- {PARAMS[k][i]}: {f(x['mid'])} ({f(x['low'])} – {f(x['high'])}). {src}")
        a = v["area_prices"]
        if a:
            L.append(T(f"متوسط المنطقة للمتر: {_n(a['mean'])}، والوسيط {_n(a['median'])}، والنطاق {_n(a['p10'])} – {_n(a['p90'])} ({a['count']} سعر)",
                       f"Area price per m²: average {_n(a['mean'])}, median {_n(a['median'])}, range {_n(a['p10'])} – {_n(a['p90'])} ({a['count']} prices)"))
        t = v["price_trend"]
        if t:
            where = t["city"] or T("كل المدن المتاحة بياناتها", "all cities we have data for")
            lo, hi = t["typical_range_pct"]
            L.append(T(f"اتجاه الأسعار ({where}، من {t['from']} إلى {t['to']}): {t['change_pct']:+.1f}%، ونصف المجموعات بين {lo:+.1f}% و{hi:+.1f}% ({t['groups']} مجموعة). ",
                       f"Price trend ({where}, {t['from']} to {t['to']}): {t['change_pct']:+.1f}%, half of the groups between {lo:+.1f}% and {hi:+.1f}% ({t['groups']} groups). ") + t["note"][lang])
        L += [T("مصادر البيانات:", "Data sources:"), *(f"- {x['name']}" + (f": {x['url']}" if x["url"] else "") for x in v["data_sources"])]
        if v["inputs_not_used"]:
            L.append(T("بيانات اتسجلت ولم تؤثر على الرقم: ", "Recorded but did not affect the figure: ") + ", ".join(v["inputs_not_used"]))
    if r.get("market_indicators"):
        unit = {"units": T("وحدة", "homes"), "m2": T("م²", "m²"), "rooms": T("غرفة", "rooms"), "pct": "%", "usd": T("دولار", "USD")}
        L += ["", T("== العرض والطلب في السوق (للاسترشاد، ولم يدخل في حساب القيمة) ==", "== Supply and demand (for information, not used in the values) ==")]
        L += [f"- {x['name'][lang]} ({x['area'][lang]}{T('،', ',')} {x['period']}): {x['value']:,g} {unit[x['unit']]}. {x['source']}: {x['source_url']}" for x in r["market_indicators"]]
    return "\n".join(L + ["", T("إصدار الموديل: ", "Model version: ") + r["model_version"], T("آخر تحديث للبيانات: ", "Data updated: ") + str(r["data_updated_at"]), r["disclaimer"][lang]])


# What the appraiser adds to the report, in the order of the guide template (annex 2 of decision 191 of 2026): key -> (Arabic, English)
DETAILS = {"company": ("اسم الشركة المقيّمة", "Appraisal company"), "client": ("العميل", "Client"), "owner": ("مالك العقار", "Owner of the property"),
           "assignment_date": ("تاريخ التكليف", "Assignment date"), "inspection_date": ("تاريخ المعاينة", "Inspection date"), "report_date": ("تاريخ إصدار التقرير", "Report issue date"),
           "report_no": ("رقم الإصدار", "Issue number"), "purpose": ("الغرض من التقييم", "Purpose of the valuation"), "intended_users": ("مستخدمو التقرير", "Intended users"),
           "ownership": ("حقوق الملكية (من مستندات المالك)", "Property rights (from the owner's documents)"), "legal_documents": ("المستندات القانونية", "Legal documents"),
           "boundaries": ("حدود العقار", "Boundaries of the property"), "current_use": ("الاستخدام الحالي", "Current use"), "best_use": ("أعلى وأفضل استخدام", "Highest and best use"),
           "inspection_extent": ("مدى المعاينة (ميدانية، أو بناءً على صور ومستندات)", "Extent of inspection (on site, or from photos and documents)"), "inspection_notes": ("وصف المعاينة", "Inspection findings"),
           "information_limits": ("القيود على المعلومات", "Restrictions on information"), "special_assumptions": ("فروض خاصة", "Special assumptions"),
           "esg_factors": ("العوامل البيئية والاجتماعية والحوكمة المؤثرة", "Environmental, social and governance factors considered"),
           "final_value": ("القيمة النهائية التي يعتمدها الخبير وأسبابها", "Final value adopted by the appraiser, and why"), "reviewer": ("تمت مراجعة التقرير داخليًا بواسطة", "Reviewed internally by"),
           "appraiser": ("اسم الخبير", "Appraiser"), "qualifications": ("مؤهلات الخبير", "Appraiser's qualifications"), "registration_no": ("رقم القيد في الهيئة العامة للرقابة المالية", "Registration number, Financial Regulatory Authority")}
# The ten points of the appraiser's certificate in the same template
DECLARATION = (("التقييم والتقرير تما وفقًا لأفضل علم للخبير", "The valuation and report were made to the best of the appraiser's knowledge"),
               ("التحليل والنتائج مقيدة بالمحددات الواردة في التقرير فقط", "The analysis and results are limited only by the conditions stated in the report"),
               ("لا توجد للخبير مصلحة في العقار، أو ذُكر خلاف ذلك", "The appraiser has no interest in the property, or it is stated"),
               ("أتعاب الخبير لا تعتمد على نتيجة التقييم أو التقرير", "The fees do not depend on the result of the valuation or the report"),
               ("لم يُطلب من الخبير تحقيق نتيجة معينة، ولا علاقة له بالأطراف المعنية بالعقار", "No particular result was requested, and the appraiser has no tie to the parties"),
               ("التقييم متوافق مع المعايير وميثاق الشرف، وأي اختلاف عنها مذكور", "The valuation follows the standards and the code of ethics, and any departure is stated"),
               ("لدى الخبير المؤهلات العلمية المطلوبة", "The appraiser holds the required qualifications"),
               ("لدى الخبير خبرة كافية بالمنطقة ونوع العقار", "The appraiser has enough experience of the area and property type"),
               ("عاين الخبير العقار شخصيًا، ودرجة المعاينة أو سبب عدمها مذكور", "The appraiser inspected the property in person; the extent, or the reason it was not done, is stated"),
               ("لم يشارك في جزء هام من التقييم أو التقرير أحد غير المذكورين فيه", "Nobody beyond those named had a significant part in the valuation or the report"))
CENTRAL_BANK = (("القيمة وقت التملك", "Value when acquired"), ("التغيرات في قيمة الأصل الضامن منذ تملكه", "Changes in the value of the collateral since then"),
                ("تغيرات السوق وأثرها على قيمة الأصل", "Market changes and their effect on the value"), ("القيمة البيعية للأصول المثيلة وقت التقييم", "Sale value of similar assets at the valuation date"),
                ("تكاليف البنك لإتمام البيع", "The bank's costs of completing a sale"), ("الديون الممتازة التي تُغطى من حصيلة البيع", "Senior debts to be covered from the sale"),
                ("المخاطر المحتملة على الأصل", "Risks the asset may face"), ("الأسس والافتراضات", "Bases and assumptions"))
APPENDICES = (("صور الموقع والمعاينة", "Photos of the site and the inspection"), ("جداول المقارنات", "Comparables tables"), ("المستندات القانونية", "Legal documents"),
              ("حسابات الدخل أو الإهلاك", "Income or depreciation calculations"))
APPROACHES = {"market": ("السوق (المقارنة)", "Market (comparison)"), "income": ("الدخل", "Income"), "cost": ("التكلفة", "Cost")}
ROLES = {"basis": ("الأساس", "Basis of the value"), "check": ("للمراجعة فقط", "Check only"), "not_used": ("لم يُستخدم", "Not used")}
PROPERTY = {"subtype": ("النوع", "Type"), "rooms": ("الغرف", "Rooms"), "star_rating": ("عدد النجوم", "Star rating"), "bathrooms": ("الحمامات", "Bathrooms"), "floor": ("الدور", "Floor"), "total_floors": ("أدوار المبنى", "Floors in the building"),
            "elevator": ("أسانسير", "Lift"), "outdoor_area_m2": ("مساحة خارجية م²", "Outdoor area m²"), "year_built": ("سنة البناء", "Year built"), "building_age": ("عمر المبنى", "Building age"),
            "structural_condition": ("الحالة الإنشائية", "Structural condition"), "finishing": ("التشطيب", "Finishing"), "furnished": ("الفرش", "Furnishing"), "view": ("الإطلالة", "View"),
            "utilities": ("المرافق", "Utilities"), "annual_rent": ("الإيجار السنوي الفعلي", "Actual yearly rent"), "features": ("تجهيزات وعناصر تميز", "Features")}
CODES = {"structural_condition": {"excellent": "ممتازة", "good": "جيدة", "fair": "متوسطة", "poor": "سيئة"}, "finishing": {"none": "بدون تشطيب", "semi": "نصف تشطيب", "full": "تشطيب كامل", "luxury": "تشطيب فاخر"},
         "furnished": {"no": "غير مفروش", "partly": "مفروش جزئيًا", "yes": "مفروش"}, "view": {"street": "شارع", "main_road": "شارع رئيسي", "garden": "حديقة", "water": "مياه"},
         "utilities": {"electricity": "كهرباء", "water": "مياه", "sewage": "صرف صحي", "gas": "غاز"}}


def check_details(details):
    """The appraiser's entries as single-line text. Unknown names are refused so that nothing is dropped in silence."""
    d = {} if details is None else details
    if not isinstance(d, dict):
        raise ValueError("details must be an object")
    unknown = sorted(set(d) - set(DETAILS))
    if unknown:
        raise ValueError(f"unknown details: {', '.join(map(str, unknown))}")
    return {k: " ".join(str(v).split())[:500] for k, v in d.items() if v is not None and str(v).strip()}


def _comparables_table(v, lang):
    """The comparables table of the template. The adjustment is the model's price of the differences, not a separate opinion."""
    i, ar = (0 if lang == "ar" else 1), lang == "ar"
    T = lambda a, e: a if ar else e
    L = [T("م | الموقع | المساحة م² | سعر المتر | التعديل % | السعر المعدل | أساس السعر والتاريخ", "No. | Location | Area m² | Price per m² | Adjustment % | Adjusted price | Price basis and date")]
    for n, c in enumerate(v["comparables"], 1):
        adj = c.get("adjustment_pct")
        L.append(" | ".join([str(n), T("، ", ", ").join(x for x in (c["city"], _place(c)) if x), f"{c['area_m2']:,g}", _n(c["price_per_m2"]), "-" if adj is None else f"{adj:+.1f}%",
                             "-" if adj is None else _n(c["adjusted_price_per_m2"]), f"{BASES[c['price_basis']][i]}{T('، ', ', ')}{c['date']}"]))
    if any(c.get("adjustment_pct") is not None for c in v["comparables"]):
        L.append(T("التعديل يحسبه الموديل من فروق الخصائص بين العقار والمثيل: المساحة والنوع والموقع والتاريخ وغيرها. وهو ليس دليلًا مستقلًا عن الموديل، وعلى الخبير مراجعته.",
                   "The model works out the adjustment from the differences between the property and the comparable: area, type, place, date and others. It is not evidence independent of the model, and the appraiser must review it."))
    return L


def _income_table(x, lang):
    i, ar = (0 if lang == "ar" else 1), lang == "ar"
    names = (("gross_income", "الدخل السنوي الإجمالي", "Gross yearly income"), ("vacancy_allowance", "خصم الشواغر", "Vacancy allowance"), ("operating_expenses", "مصروفات التشغيل", "Operating expenses"),
             ("net_operating_income", "صافي الدخل التشغيلي", "Net operating income"))
    money = lambda n: f"{_n(n)} جنيه" if ar else f"EGP {_n(n)}"
    t = x["income"]
    return [*(f"- {n[1 + i]}: {money(t[n[0]])}" for n in names), f"- {PARAMS['cap_rate'][i]}: {100 * t['cap_rate']:.2f}%", f"- {'القيمة المقدرة' if ar else 'Estimated value'}: {money(x['value_mid'])}"]


def _reconciliation(v, lang):
    """Estimated value of each approach and how much the result rests on it."""
    i, ar = (0 if lang == "ar" else 1), lang == "ar"
    L = ["الأسلوب | القيمة المقدرة | درجة الاعتماد | ملاحظات" if ar else "Approach | Estimated value | Reliance | Notes"]
    for x in v.get("approaches") or []:
        note = [x["note"][lang]] if x["note"] else []
        if x["difference_pct"] is not None:
            note.append(f"الفرق عن التقدير {x['difference_pct']:+.1f}%" if ar else f"{x['difference_pct']:+.1f}% from the estimate")
            if not x["within_range"]:
                note.append("خارج نطاق التقدير، ويجب تفسير السبب" if ar else "outside the range of the estimate, and the reason must be explained")
        L.append(" | ".join([APPROACHES[x["approach"]][i], "-" if x["value_mid"] is None else _n(x["value_mid"]), ROLES[x["role"]][i], ("؛ " if ar else "; ").join(note) or "-"]))
    return L


def appraiser_section(r, details=None, lang="ar"):
    """What valuation reports must also state: basis, approaches, limits, and the parts only a registered appraiser can fill.

    Follows standard 106 para 30-6 and the guide template (annex 2) of the Egyptian standards, decision 191 of 2026; see docs/REPORT_STANDARDS.md.
    Never sent to the language model.
    """
    i, ar = (0 if lang == "ar" else 1), lang == "ar"
    T = lambda a, e: a if ar else e
    d, p, blank = check_details(details), r["property"], T("(يستكمله الخبير)", "(to be completed by the appraiser)")
    show = lambda k, v: (T("نعم", "yes") if v else T("لا", "no")) if isinstance(v, bool) else T("، ", ", ").join(show(k, x) for x in v) if isinstance(v, list) else (
        CODES.get(k, {}).get(v, v) if ar else v) if isinstance(v, str) else f"{v:g}" if k == "year_built" else f"{v:,g}"
    sale, rent = r["market_value"], r["rental_value"]
    named = ((sale, T("القيمة السوقية", "Market value")), (rent, T("القيمة الإيجارية السنوية", "Yearly rental value")))
    used = {v["method"] for v, _ in named}
    basis = {v["data_basis"] for v, _ in named} | {x["price_basis"] for v, _ in named for x in v["data_sources"]}
    roles = {x["approach"]: x["role"] for x in sale.get("approaches") or []}
    checked = any(roles.get(k) == "check" for k in ("market", "income"))  # the cost check rests on assumptions, so it does not count as a second approach here
    given = [f"- {n[i]}: {show(k, p[k])}" for k, n in PROPERTY.items() if p.get(k) not in (None, "", [])]
    L = [T("== وصف العقار كما أدخله المستخدم ==", "== Property as entered =="), *(given or [T("- لم تُدخل خصائص إضافية.", "- No further characteristics were entered.")]), "",
         T("== أساس القيمة والأسلوب ==", "== Basis of value and approach =="),
         T("- القيمة السوقية: المبلغ المتوقع لبيع العقار في تاريخ التقييم بين بائع ومشترٍ راغبين ومستقلين، بعد تسويق مناسب ودون إجبار (المعيار 102).",
           "- Market value: the amount expected from a sale on the valuation date between a willing and independent seller and buyer, after proper marketing and without compulsion (standard 102)."),
         T("- القيمة الإيجارية: المقابل السنوي المتوقع لتأجير العقار بنفس الشروط (الإيجار السوقي، المعيار 102).", "- Rental value: the yearly amount expected from letting the property on the same terms (market rent, standard 102)."),
         T("- العملة: الجنيه المصري.", "- Currency: Egyptian pound."),
         T("- التقدير على الاستخدام المدخل. النظام لا يحلل أعلى وأفضل استخدام.", "- The estimate is for the use entered. The system does not analyse the highest and best use.")]
    if used & {"hedonic_model", "published_prices"}:
        L.append(T("- أسلوب السوق: مقارنة بأسعار عقارات من نفس الاستخدام.", "- Market approach: comparison with prices of properties of the same use."))
    if used & {"income", "yield"} or checked:
        L.append(T("- أسلوب الدخل: رسملة الدخل السنوي بمعدل عائد.", "- Income approach: yearly income capitalised at a yield."))
    if roles.get("cost") == "check":
        L.append(T("- أسلوب التكلفة: للمراجعة فقط، من متوسطات منشورة للأرض والبناء وليس من مقايسة للعقار.", "- Cost approach: a check only, from published averages for land and building, not from a survey of the property."))
    else:
        L.append(T("- أسلوب التكلفة: لم يُستخدم، لعدم توفر تكلفة بناء موثقة لهذا النوع في هذه المدينة.", "- Cost approach: not used, because no sourced construction cost is held for this type in this city."))
    for v, name in named:
        if v["status"] == "ok" and v["comparables"]:
            L += ["", T(f"== جدول المقارنات: {name} ==", f"== Comparables: {name} =="), *_comparables_table(v, lang)]
    for x in sale.get("approaches") or []:
        if x["income"]:
            L += ["", T("== أسلوب الدخل ==", "== Income approach =="), *_income_table(x, lang)]
    if b := sale.get("building_cost"):
        L += ["", T("== تكلفة بناء المبنى من غير الأرض (للعلم) ==", "== Cost of the building without land (information) =="),
              T(f"- من {b['value_low']:,} إلى {b['value_high']:,} جنيه، والمعتاد {b['value_mid']:,} جنيه.", f"- EGP {b['value_low']:,} to {b['value_high']:,}, usually {b['value_mid']:,}."),
              f"- {b['note'][lang]}."]
    for v, name in named:
        if v["status"] == "ok" and v.get("approaches"):
            L += ["", T(f"== التوفيق بين الأساليب: {name} ==", f"== Reconciliation: {name} =="), *_reconciliation(v, lang)]
    L += ["", T("== محددات التقدير ==", "== Limiting conditions ==")]
    if "asking" in basis:
        L.append(T("- جزء من الأسعار المستخدمة أسعار إعلانات (السعر المطلوب)، وليست أسعار بيع أو إيجار فعلية. المعايير لا تكتفي بأسعار العروض وحدها (المعيار 103، الملحق 10-2)، وعلى الخبير دعمها بصفقات فعلية إن وجدت.",
                   "- Some of the prices used are asking prices from adverts, not completed sales or lettings. The standards do not accept offers as the only evidence (standard 103, annex 10-2); the appraiser should support them with completed deals where there are any."))
    if sale["method"] in ("income", "yield") and not checked:
        L.append(T("- القيمة السوقية هنا من أسلوب الدخل وحده، والمعايير ترى أنه لا يُعتمد عليه بمفرده (المرفق 1، 4-6-3). على الخبير إضافة أسلوب آخر.",
                   "- The market value here comes from the income approach alone, which the standards say should not be relied on by itself (annex 1, 4-6-3). The appraiser should add another approach."))
    L += [T("- النظام لم يعاين العقار ولم يراجع مستندات الملكية. التقدير مبني على أن المعلومات المقدمة صحيحة وكاملة.", "- The system did not inspect the property or check title documents. The estimate assumes the information supplied is correct and complete."),
          T("- أسعار السوق ومعدلات العائد من مصادر الغير المذكورة في التقرير، ولم يتحقق النظام من كل سعر على حدة.", "- Market prices and yields come from the third parties named in the report; the system did not verify each price."),
          T("- التلوث والضوضاء غير داخلين في الحساب، لعدم توفر بيانات تغطي مصر.", "- Pollution and noise are not in the calculation, because no data covers Egypt."),
          T("- القيمة خاصة بتاريخ التقييم، وقد تتغير بتغير السوق.", "- The value holds on the valuation date and may change with the market."),
          T("- لا يجوز إعادة استخدام التقرير لغرض آخر دون موافقة خطية مسبقة.", "- The report may not be reused for another purpose without prior written consent."), "",
          T("== بيانات يستكملها خبير التقييم ==", "== To be completed by the appraiser =="), *(f"- {n[i]}: {d.get(k, blank)}" for k, n in DETAILS.items()), "",
          T("== شهادة الخبير ==", "== Appraiser's certificate =="), *(f"[ ] {n}. {x[i]}" for n, x in enumerate(DECLARATION, 1)), T("التوقيع والتاريخ: ....................", "Signature and date: ...................."), "",
          T("== ملحق البنك المركزي (للتمويل البنكي، يستكمله الخبير) ==", "== Central Bank annex (for bank finance, completed by the appraiser) =="), *(f"{n}. {x[i]}: ...................." for n, x in enumerate(CENTRAL_BANK, 1)), "",
          T("== الملاحق المطلوب إرفاقها ==", "== Appendices to attach =="), *(f"[ ] {x[i]}" for x in APPENDICES), "",
          T("== بيان الالتزام (يؤكده الخبير وحده) ==", "== Compliance statement (for the appraiser alone to confirm) =="),
          T("[ ] تم إعداد هذا التقرير وفقًا للمعايير المصرية للتقييم العقاري وتقييم الآلات والمعدات (إصدار 2026).", "[ ] This report was prepared under the Egyptian standards for the valuation of real estate, machinery and equipment (2026 edition)."), "",
          T("لا يجوز نشر التقرير أو الإشارة إليه أو إلى القيمة أو اسم الخبير دون موافقته المكتوبة.", "The report, its value and the appraiser's name may not be published or cited without the appraiser's written consent."),
          T("هذه مسودة من نظام آلي، ولا تُعد تقرير تقييم متوافقًا مع المعايير إلا بعد مراجعة خبير مقيد وتوقيعه.",
            "This is a draft from an automated system. It is not a standards-compliant valuation report until a registered appraiser reviews and signs it.")]
    return "\n".join(L)
