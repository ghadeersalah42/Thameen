import json

import numpy as np
import pandas as pd
import pytest

from thameen_engine import appraisal, costs, income, llm, report
from thameen_engine.engine import InvalidProperty

AS_OF = "2026-12-24"
FLAT = {"use_type": "residential", "governorate": "محافظة القاهرة", "city": "التجمع الخامس", "street": "شارع التسعين", "compound": "Mivida", "view": "garden", "area_m2": 150,
        "subtype": "شقة", "rooms": 3, "bathrooms": 2, "year_built": 2020, "floor": 2, "elevator": True, "structural_condition": "good", "utilities": ["electricity", "water"]}
VALUE = {"status", "kind", "currency", "period", "value_low", "value_mid", "value_high", "price_per_m2", "monthly", "confidence", "method", "data_basis", "data_as_of", "top_factors",
         "comparables", "comparables_level", "comparables_summary", "area_prices", "assumptions", "reasons", "published_prices", "data_sources", "inputs_not_used", "price_trend", "approaches", "building_cost"}


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    appraisal.LOGS = tmp_path_factory.mktemp("logs")
    return appraisal.Service()


@pytest.fixture(scope="module")
def flat(svc):
    return svc.appraise(FLAT, as_of=AS_OF)


@pytest.fixture(scope="module")
def published(svc):
    """The service as it answers where adverts are too few: shops, offices and industrial units without their models."""
    s = appraisal.Service()
    for k in [k for k in s.eng.contexts if k.split("_")[0] in ("commercial", "office", "industrial")]:
        del s.eng.contexts[k]
    return s


def test_both_values_with_everything_the_guide_asks_for(flat):
    json.dumps(flat, allow_nan=False)
    assert flat["status"] == "ok" and flat["property"]["governorate"] == "القاهرة" and flat["data_updated_at"]
    for k in ("market_value", "rental_value"):
        v = flat[k]
        assert set(v) == VALUE and v["value_low"] <= v["value_mid"] <= v["value_high"]
        assert v["top_factors"] and v["data_sources"] and v["data_as_of"] and v["confidence"]["reasons"]
        assert v["comparables_summary"]["min"] <= v["comparables_summary"]["mean"] <= v["comparables_summary"]["max"] and v["area_prices"]["scope"] == "compound"


def test_rental_value_is_per_year(svc, flat):
    month = svc.eng.valuate({"use_type": "residential", "deal_type": "rent", "city": "القاهرة الجديدة", "compound": "Mivida", "area_m2": 150, "subtype": "شقة", "rooms": 3, "bathrooms": 2,
                             "floor": 2, "view": "garden", "building_age": 6}, as_of=AS_OF)
    r = flat["rental_value"]
    assert r["period"] == "year" and r["value_mid"] == month["value_mid"] * 12 and r["monthly"]["value_mid"] == month["value_mid"]
    assert r["comparables"][0]["price_per_m2"] == month["comparables"][0]["price_per_m2"] * 12
    assert 0.02 < r["value_mid"] / flat["market_value"]["value_mid"] < 0.2


def test_fields_without_data_are_declared(flat):
    unused = set(flat["market_value"]["inputs_not_used"])
    assert {"street", "year_built", "elevator", "structural_condition", "utilities"} <= unused and not unused & {"compound", "rooms", "area_m2", "city", "floor", "view"}


@pytest.mark.parametrize("p", [{"use_type": "residential", "area_m2": 120}, {"use_type": "commercial", "area_m2": 60}, {"use_type": "office", "area_m2": 200},
                               {"use_type": "industrial", "area_m2": 1500}, {"use_type": "hotel", "area_m2": 9000, "rooms": 100}, {"use_type": "land", "area_m2": 1000}])
def test_every_property_type_is_covered(svc, p):
    r = svc.appraise({**p, "city": "القاهرة الجديدة"}, as_of=AS_OF)
    json.dumps(r, allow_nan=False)
    assert r["market_value"]["status"] == "ok" and r["status"] == "ok"
    for v in (r["market_value"], r["rental_value"]):
        assert v["reasons"] if v["status"] != "ok" else (v["data_basis"] != "synthetic" and v["top_factors"] and v["data_sources"] and v["value_low"] < v["value_mid"] < v["value_high"])
        if v["status"] == "ok" and v["method"] != "hedonic_model":
            assert v["confidence"]["level"] == "low"
    assert report.appraisal_report(r) and report.appraisal_report(r, "en")


def test_published_rent_is_multiplied_to_a_year(published):
    v = published.appraise({"use_type": "industrial", "city": "العاشر من رمضان", "area_m2": 1000}, as_of=AS_OF)["rental_value"]
    assert v["value_mid"] == 128 * 12 * 1000 and v["published_prices"][0]["price_per_m2_min"] == 1200


def test_yield_link_by_hand(published):
    a = {"cap_rate": 0.08, "vacancy": 0.1, "expense_ratio": 0.2}
    r = published.appraise({"use_type": "industrial", "city": "6 أكتوبر", "area_m2": 1000, "assumptions": a}, as_of=AS_OF)
    assert r["market_value"]["method"] == "yield" and r["market_value"]["value_mid"] == round(241 * 12 * 1000 * 0.9 * 0.8 / 0.08)


def test_actual_rent_is_used_for_market_value(svc):
    r = svc.appraise({"use_type": "office", "city": "القاهرة الجديدة", "area_m2": 100, "annual_rent": 1_000_000, "assumptions": {"cap_rate": 0.08, "vacancy": 0.1, "expense_ratio": 0.2}}, as_of=AS_OF)
    assert r["market_value"]["method"] == "income" and r["market_value"]["value_mid"] == 9_000_000


def test_nearby_cities_must_be_similar(published, monkeypatch):
    badr = {"use_type": "office", "city": "بدر", "area_m2": 100}
    own = published.appraise(badr, as_of=AS_OF)["market_value"]
    assert own["method"] == "published_prices" and own["value_high"] <= 45_000 * 100  # completed office auctions in Badr itself
    ranges = published.eng.ranges
    monkeypatch.setattr(published.eng, "ranges", ranges[~((ranges.city == "بدر") & (ranges.use_type == "office") & ranges.ppm2_min.notna())])
    r = published.appraise(badr, as_of=AS_OF)  # only the notice that auctions stopped at 45,000 per m2 is left
    assert r["status"] == "insufficient_data" and r["market_value"]["reasons"] and r["market_value"]["value_mid"] is None
    assert not published._similar("بدر", "القاهرة الجديدة", "office")


def test_old_or_future_prices_are_left_out(svc):
    assert svc.appraise({"use_type": "office", "city": "القاهرة الجديدة", "area_m2": 100}, as_of="2026-01-15")["market_value"]["status"] != "ok"


@pytest.mark.parametrize("bad", [{"governorate": "الجيزة"}, {"colour": "red"}, {"year_built": 2090}, {"structural_condition": "ok"}, {"utilities": "water"}, {"lat": 30.0},
                                 {"elevator": "yes"}, {"area_m2": None}, {"assumptions": {"tax": 1}}, {"street": 5}])
def test_bad_input_is_refused(svc, bad):
    p = {"use_type": "office", "governorate": "القاهرة", "city": "القاهرة الجديدة", "area_m2": 100, "annual_rent": 1000}
    with pytest.raises(InvalidProperty):
        svc.appraise({**p, **bad}, as_of=AS_OF)


def test_exact_location_reports_nearby_services(svc):
    r = svc.appraise({"use_type": "residential", "city": "القاهرة الجديدة", "area_m2": 120, "lat": 30.03, "lon": 31.47}, as_of=AS_OF)
    assert r["location"]["precision"] == "exact" and set(r["location"]["nearest_km"]) >= {"metro", "school", "hospital"}


def test_price_map(svc):
    m = svc.price_map("residential", "sale")
    json.dumps(m, allow_nan=False)
    z = m["zones"][0]
    d = svc.real[(svc.real.use_type == "residential") & (svc.real.deal_type == "sale") & (svc.real.city == z["city"]) & (svc.real.district == z["district"])]
    d = d[d.listing_date >= svc.real[(svc.real.use_type == "residential") & (svc.real.deal_type == "sale")].listing_date.max() - np.timedelta64(365, "D")]
    assert z["count"] == len(d) and z["median"] == round(d.price_per_m2.median()) and min(x["count"] for x in m["zones"]) >= 5
    assert {x["price_class"] for x in m["zones"]} == {1, 2, 3, 4, 5}
    g = svc.price_geojson("residential", "sale", city="القاهرة الجديدة")
    ring = next(f for f in g["features"] if f["geometry"]["type"] == "MultiPolygon")["geometry"]["coordinates"][0][0]
    assert ring[0] == ring[-1] and 31 < ring[0][0] < 32 and 29 < ring[0][1] < 31
    assert svc.price_map("office")["zones"][0]["data_basis"] == "real" and svc.price_map("hotel")["reasons"]
    assert svc.price_map("land")["level"] == "city"


def test_trends_status_and_lists(svc):
    t = svc.price_trends("residential", "sale", "التجمع الخامس")
    assert len(t["points"]) >= 2 and min(p["count"] for p in t["points"]) * 10 >= max(p["count"] for p in t["points"])
    assert not svc.price_trends("hotel")["points"] and svc.data_status()["data_updated_at"]
    o = svc.options()
    assert {u["code"] for u in o["use_type"]} == set(appraisal.USE_TYPES) and "بدر" in o["governorates"]["القاهرة"] and "Mivida" in svc.options("القاهرة الجديدة")["compounds"]
    json.dumps([t, o, svc.data_status()], allow_nan=False)
    with pytest.raises(InvalidProperty):
        svc.price_map("castle")


def test_report_and_audit(svc, flat):
    class Fake:
        def __init__(self, t): self.t = t
        def generate(self, prompt, as_json=False): return self.t
    base = report.appraisal_report(flat)
    assert "القيمة الإيجارية السنوية" in base and f"{flat['rental_value']['value_mid']:,}" in base
    facts = report.appraisal_summary(flat)
    ok = llm.write_report(flat, "ar", Fake(facts.replace("العقار شقة", "العقار هو شقة")))
    assert facts in base and ok["source"] == "llm" and "العقار هو شقة" in ok["text"] and "== القيمة السوقية ==" in ok["text"]
    mid, low = (f"{flat['market_value'][k]:,}" for k in ("value_mid", "value_low"))
    for bad in (facts + " 987654321", facts.replace(mid, "X").replace(low, mid).replace("X", low), facts.split(". ")[0], facts.replace("شقة", "وحدة"), facts + " 不完", facts.replace("متوسطة", "عالية").replace("منخفضة", "عالية"),
                facts.replace("السنوية", "الشهرية"), facts + " ننصح بالشراء.", "", None):
        out = llm.write_report(flat, "ar", Fake(bad))
        assert out["source"] == "template" and out["text"] == llm.write_report(flat, "ar", Fake(None))["text"], bad
    text = (appraisal.LOGS / "audit.jsonl").read_text(encoding="utf-8")
    assert "شارع التسعين" not in text and json.loads(text.splitlines()[0])["model_version"] == flat["model_version"]


def test_price_trend_is_shown_and_never_moves_the_value(svc, flat):
    t = flat["market_value"]["price_trend"]
    row = svc._trend[(svc._trend.deal_type == "sale") & (svc._trend.city == flat["property"]["city"])].iloc[0]
    assert t["scope"] == "city" and t["change_pct"] == pytest.approx(100 * row.change_median, abs=0.05) and t["groups"] == row.groups and t["source_url"]
    assert svc.appraise({"use_type": "residential", "city": "بدر", "area_m2": 100}, as_of=AS_OF)["market_value"]["price_trend"]["scope"] == "all_cities"
    assert svc.price_trends("residential", "sale", "التجمع الخامس")["same_compounds"] == t and svc.price_trends("office")["same_compounds"] is None
    kept, svc._trend = svc._trend, None  # the file goes if the owners of the adverts refuse permission
    try:
        r = svc.appraise(FLAT, as_of=AS_OF)
    finally:
        svc._trend = kept
    assert r["market_value"]["price_trend"] is None and r["market_value"]["value_mid"] == flat["market_value"]["value_mid"] and llm.write_report(r)["text"]


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_report_covers_what_valuation_standards_ask_for(svc, flat, lang):
    d = {"purpose": "تمويل عقاري", "appraiser": "خبير تجريبي", "inspection_date": "2026-12-20"}
    text = llm.write_report(flat, lang, details=d)["text"]
    i = 0 if lang == "ar" else 1
    assert all(x in text for x in d.values()) and all(n[i] in text for n in report.DETAILS.values()) and all(x[i] in text for x in report.DECLARATION)
    assert text.count(("(يستكمله الخبير)", "(to be completed by the appraiser)")[i]) == len(report.DETAILS) - len(d)
    assert ("أسلوب السوق", "Market approach")[i] in text and ("أسعار إعلانات", "asking prices")[i] in text and "2020" in text
    hotel = llm.write_report(svc.appraise({"use_type": "hotel", "city": "الغردقة", "area_m2": 9000, "rooms": 200}, as_of=AS_OF), lang)["text"]
    assert ("أسلوب الدخل", "Income approach")[i] in hotel and report.PARAMS["cap_rate"][i] in hotel
    with pytest.raises(ValueError):
        llm.write_report(flat, lang, details={"phone": "1"})


def test_appraiser_details_never_reach_the_model_or_the_log(svc, flat):
    class Spy:
        def generate(self, prompt, as_json=False):
            self.prompt = prompt
            return report.appraisal_summary(flat)
    spy = Spy()
    out = llm.write_report(flat, "ar", spy, {"appraiser": "خبير تجريبي", "client": "عميل تجريبي"})
    assert out["source"] == "llm" and "عميل تجريبي" in out["text"] and "تجريبي" not in spy.prompt
    assert "عميل تجريبي" not in (appraisal.LOGS / "audit.jsonl").read_text(encoding="utf-8")


def test_land_rent_follows_the_published_rule(svc):
    base = {"use_type": "land", "city": "العاشر من رمضان", "area_m2": 1000}
    for subtype, status in (("صناعي", "published"), ("تجاري إداري", "assumption"), (None, "assumption")):
        r = svc.appraise({**base, "subtype": subtype}, as_of=AS_OF)
        sale, rent = r["market_value"], r["rental_value"]
        assert rent["method"] == "yield" and rent["period"] == "year" and rent["confidence"]["level"] == "low"
        assert rent["value_mid"] == pytest.approx(0.05 * sale["value_mid"], abs=1) and rent["monthly"]["value_mid"] == pytest.approx(rent["value_mid"] / 12, abs=1)
        assert rent["inputs_not_used"] == sale["inputs_not_used"] and rent["top_factors"][1:] == sale["top_factors"][:4]
        assert set(rent["assumptions"]) == {"cap_rate"} and rent["assumptions"]["cap_rate"]["status"] == status
        assert any("masrawy.com" in d["url"] for d in rent["data_sources"])
        assert any("الصناعية بس" in x["ar"] for x in rent["confidence"]["reasons"]) == (status == "assumption")
    own = svc.appraise({**base, "assumptions": {"cap_rate": 0.07}}, as_of=AS_OF)["rental_value"]
    assert own["assumptions"]["cap_rate"]["status"] == "appraiser"
    with pytest.raises(InvalidProperty):
        svc.appraise({**base, "annual_rent": 50000}, as_of=AS_OF)


def test_price_derived_from_rent_must_be_plausible(published):
    """Ordinary office rents with Grade A yields can give a price below homes in the same city: refused, unless the appraiser sets the yield."""
    base = {"use_type": "office", "city": "الدقي", "area_m2": 120}
    r = published.appraise(base, as_of=AS_OF)
    assert r["rental_value"]["method"] == "published_prices"
    assert r["market_value"]["status"] == "insufficient_data" and any("معدل عائد" in x["ar"] for x in r["market_value"]["reasons"])
    own = published.appraise({**base, "assumptions": {"cap_rate": 0.08}}, as_of=AS_OF)["market_value"]
    assert own["status"] == "ok" and own["method"] == "yield"


def test_few_adverts_in_the_city_fall_back_to_published_prices(svc):
    r = svc.appraise({"use_type": "office", "city": "أكتوبر الجديدة", "area_m2": 100}, as_of="2026-12-26")["market_value"]
    assert r["method"] == "published_prices" and r["confidence"]["level"] == "low"


def test_office_without_a_point_is_near_the_city_median(svc):
    """Without a location the model once gave Nasr City offices three times the median advertised rent."""
    d = svc.real[(svc.real.use_type == "office") & (svc.real.deal_type == "rent") & (svc.real.city == "مدينة نصر")]
    r = svc.appraise({"use_type": "office", "city": "مدينة نصر", "area_m2": 120}, as_of="2026-12-26")
    v = r["rental_value"]
    assert v["method"] == "hedonic_model" and 0.6 < v["price_per_m2"] / 12 / d.price_per_m2.median() < 1.6
    assert r["location"]["precision"] == "city_centre" and any("وسط إعلانات" in x["ar"] for x in v["confidence"]["reasons"])


def test_hotel_values_warn_about_class_until_actual_rates_are_given(svc):
    p = {"use_type": "hotel", "city": "الغردقة", "area_m2": 9000, "rooms": 100}
    warns = lambda r: [any("راقية" in x["ar"] for x in r[k]["confidence"]["reasons"]) for k in ("market_value", "rental_value")]
    plain, half = svc.appraise(p), svc.appraise(p | {"assumptions": {"adr": 3500}})
    actual = svc.appraise(p | {"assumptions": {"adr": 3500, "occupancy": 0.6}})
    assert warns(plain) == warns(half) == [True, True] and warns(actual) == [False, False]
    assert plain["status"] == actual["status"] == "ok" and actual["market_value"]["value_mid"] < plain["market_value"]["value_mid"]


def test_comparables_are_adjusted_by_the_differences(flat):
    """Standard 103 para 20-5: the adjustments are stated as numbers, in the same period as the price."""
    for v in (flat["market_value"], flat["rental_value"]):
        assert v["comparables"] and all(c["adjustment_pct"] is not None for c in v["comparables"])
        for c in v["comparables"]:
            assert c["adjusted_price_per_m2"] == pytest.approx(c["price_per_m2"] * (1 + c["adjustment_pct"] / 100), rel=0.01)
        raw, adj = ([c[k] for c in v["comparables"]] for k in ("price_per_m2", "adjusted_price_per_m2"))
        assert max(adj) / min(adj) < max(raw) / min(raw) or max(raw) / min(raw) < 1.6


def test_second_approach_is_a_check_and_never_moves_the_value(svc, flat):
    rows = {x["approach"]: x for x in flat["market_value"]["approaches"]}
    assert list(rows) == ["market", "income", "cost"] and rows["market"]["role"] == "basis" and rows["income"]["role"] == "check" and rows["cost"]["role"] == "not_used"
    assert rows["market"]["value_mid"] == flat["market_value"]["value_mid"]
    t = rows["income"]["income"]
    assert t["gross_income"] == flat["rental_value"]["value_mid"] and t["net_operating_income"] == pytest.approx(t["gross_income"] - t["vacancy_allowance"] - t["operating_expenses"], abs=2)
    assert rows["income"]["value_mid"] == pytest.approx(t["net_operating_income"] / t["cap_rate"], rel=1e-4)
    own = svc.appraise({**FLAT, "assumptions": {"cap_rate": 2 * t["cap_rate"]}}, as_of=AS_OF)["market_value"]
    assert own["value_mid"] == flat["market_value"]["value_mid"] and own["approaches"][1]["value_mid"] == pytest.approx(rows["income"]["value_mid"] / 2, rel=0.01)
    wide = svc.appraise({**FLAT, "assumptions": {"cap_rate": 0.9}}, as_of=AS_OF)["market_value"]
    assert wide["approaches"][1]["within_range"] is False and any("outside the range" in x["en"] for x in wide["confidence"]["reasons"])
    let = svc.appraise({"use_type": "office", "city": "القاهرة الجديدة", "area_m2": 120, "annual_rent": 2_000_000}, as_of=AS_OF)["market_value"]
    assert [x["role"] for x in let["approaches"]] == ["check", "basis", "not_used"] and let["method"] == "income"
    hotel = svc.appraise({"use_type": "hotel", "city": "الغردقة", "area_m2": 9000, "rooms": 200}, as_of=AS_OF)
    assert hotel["market_value"]["approaches"][0]["role"] == "not_used" and "4-6-3" in llm.write_report(hotel)["text"] and "4-6-3" not in llm.write_report(flat)["text"]


def test_factory_cost_is_a_check_and_never_moves_the_value(svc, monkeypatch):
    p = {"use_type": "industrial", "city": "العاشر من رمضان", "area_m2": 1000}
    v = svc.appraise(p, as_of=AS_OF)["market_value"]
    c = v["approaches"][2]
    assert c["role"] == "check" and c["value_mid"] == 33_000_000 and c["value_low"] < c["value_mid"] < c["value_high"]  # 11,000 / 0.5 + 11,000
    assert any("egyin" in x["url"] for x in v["data_sources"]) and "أسلوب التكلفة: للمراجعة فقط" in llm.write_report(svc.appraise(p, as_of=AS_OF))["text"]
    old = svc.appraise({**p, "year_built": int(AS_OF[:4]) - 25}, as_of=AS_OF)["market_value"]["approaches"][2]
    assert old["value_mid"] == 27_500_000  # half of the building is worn, the land is not
    monkeypatch.setattr("thameen_engine.costs.new_building", lambda *a, **k: None)
    bare = svc.appraise(p, as_of=AS_OF)["market_value"]
    assert (bare["value_low"], bare["value_mid"], bare["value_high"], bare["confidence"]) == (v["value_low"], v["value_mid"], v["value_high"], v["confidence"])
    for other in ({**p, "city": "العبور"}, {**p, "use_type": "commercial"}):  # no sourced land price, or no sourced building cost
        assert svc.appraise(other, as_of=AS_OF)["market_value"]["approaches"][2]["role"] == "not_used"


def test_building_cost_is_information_and_never_moves_the_value(svc, monkeypatch):
    t = costs._table()
    made_up = pd.DataFrame([{"use_type": u, "parameter": k, "low": 1000, "mid": 2000, "high": 3000, "status": "expert_estimate"}
                            for u, k in (("residential", "building_full"), ("office", "building"))])  # round test figures, not anyone's estimate
    table = pd.concat([t[t.status != "expert_estimate"], made_up], ignore_index=True)
    monkeypatch.setattr(costs, "_table", lambda: table)
    full = svc.appraise({**FLAT, "finishing": "full", "year_built": int(AS_OF[:4])}, as_of=AS_OF)
    v, area = full["market_value"], FLAT["area_m2"]
    b = v["building_cost"]
    assert (b["value_low"], b["value_mid"], b["value_high"]) == (1000 * area, 2000 * area, 3000 * area) and b["status"] == "expert_estimate"
    assert b["share_pct"] == round(100 * b["value_mid"] / v["value_mid"]) and v["approaches"][2]["role"] == "not_used"
    for lang, words in (("ar", "تقدير خبير"), ("en", "expert's estimate")):
        assert words in b["note"][lang] and words in llm.write_report(full, lang=lang)["text"]
    worn = svc.appraise({**FLAT, "finishing": "full", "year_built": int(AS_OF[:4]) - 25}, as_of=AS_OF)["market_value"]["building_cost"]
    assert worn["value_mid"] == 1000 * area
    assert svc.appraise({"use_type": "office", "city": "القاهرة الجديدة", "area_m2": 100}, as_of=AS_OF)["market_value"]["building_cost"]["value_mid"] == 200_000
    assert svc.appraise({"use_type": "industrial", "city": "العاشر من رمضان", "area_m2": 1000}, as_of=AS_OF)["market_value"]["building_cost"] is None  # it has the cost approach
    monkeypatch.setattr("thameen_engine.costs.building_only", lambda *a, **k: None)
    bare = svc.appraise({**FLAT, "finishing": "full", "year_built": int(AS_OF[:4])}, as_of=AS_OF)
    drop = lambda x: {k: y for k, y in x.items() if k != "building_cost"}
    assert drop(bare["market_value"]) == drop(v) and bare["rental_value"] == full["rental_value"]
    assert "تكلفة بناء المبنى" not in llm.write_report(bare)["text"]


def test_neighbours_must_be_alike(svc):
    """The guide widens the search to nearby areas with similar characteristics, not to any nearby area."""
    badr = svc.appraise({"use_type": "residential", "city": "بدر", "area_m2": 100}, as_of=AS_OF)  # no rents of its own, and dearer cities around it
    assert badr["market_value"]["method"] == "hedonic_model" and badr["rental_value"]["method"] == "yield"
    assert badr["rental_value"]["value_mid"] < 0.15 * badr["market_value"]["value_mid"]
    zamalek = svc.appraise({"use_type": "land", "city": "الزمالك", "area_m2": 500}, as_of=AS_OF)  # flats cost as in New Cairo, the ground does not
    assert zamalek["status"] == "insufficient_data" and any("أراضي" in x["ar"] for x in zamalek["market_value"]["reasons"]) and zamalek["market_value"]["value_mid"] is None


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_report_follows_the_guide_template(flat, lang):
    i = 0 if lang == "ar" else 1
    text = llm.write_report(flat, lang)["text"]
    assert len(report.DECLARATION) == 10 and len(report.CENTRAL_BANK) == 8
    assert all(x[i] in text for x in (*report.DECLARATION, *report.CENTRAL_BANK, *report.APPENDICES, *report.APPROACHES.values()))
    c, t = flat["market_value"]["comparables"][0], flat["market_value"]["approaches"][1]["income"]
    assert f"{c['adjustment_pct']:+.1f}%" in text and f"{c['adjusted_price_per_m2']:,}" in text and f"{t['net_operating_income']:,}" in text
    assert ("[ ] تم إعداد هذا التقرير وفقًا", "[ ] This report was prepared under")[i] in text  # never ticked by the system
    old = json.loads(json.dumps(flat))  # an appraisal stored before contract 1.2 still prints
    for v in (old["market_value"], old["rental_value"]):
        del v["approaches"]
        for x in v["comparables"]:
            del x["adjustment_pct"], x["adjusted_price_per_m2"]
    assert report.appraiser_section(old, None, lang)


def test_home_without_a_point_is_priced_like_its_city(svc):
    """With only the city and area, home rents came out twice the adverts: every advert has a point and a number of bathrooms."""
    d = svc.real[(svc.real.use_type == "residential") & (svc.real.city == "القاهرة الجديدة") & (svc.real.subtype == "شقة") & svc.real.area_m2.between(130, 170)]
    base = {"use_type": "residential", "city": "القاهرة الجديدة", "area_m2": 150, "rooms": 3, "subtype": "شقة"}
    for furnished in ("no", "yes"):
        r = svc.appraise({**base, "furnished": furnished}, as_of=AS_OF)
        same = d.furnished == "yes" if furnished == "yes" else ~d.furnished.isin(["yes", "partly"])
        rents = d[(d.deal_type == "rent") & same & (d.listing_date >= "2026-10-01")].price_per_m2.median()  # priced at the latest adverts
        assert r["rental_value"]["price_per_m2"] / 12 == pytest.approx(rents, rel=0.35)
        assert any("bathrooms" in x["en"] for x in r["rental_value"]["confidence"]["reasons"]) and r["location"]["precision"] == "city_centre"
    assert r["market_value"]["price_per_m2"] == pytest.approx(d[d.deal_type == "sale"].price_per_m2.median(), rel=0.35)


def test_home_yield_is_measured_and_depends_on_furnishing(svc):
    y = {f: income.assumptions("residential", furnished=f)["cap_rate"] for f in (None, "no", "partly", "yes")}
    assert y[None] == y["no"] and y["no"]["mid"] < y["partly"]["mid"] < y["yes"]["mid"] and all(x["status"] == "own_data" for x in y.values())
    assert income.assumptions("residential", overrides={"cap_rate": 0.05}, furnished="yes")["cap_rate"]["mid"] == 0.05
    badr = svc.appraise({"use_type": "residential", "city": "بدر", "area_m2": 100}, as_of=AS_OF)
    assert badr["rental_value"]["assumptions"]["cap_rate"]["mid"] == y["no"]["mid"] and "measured from" in llm.write_report(badr, "en")["text"]


def test_supply_and_demand_are_shown_and_never_used(svc, flat):
    m = flat["market_indicators"]
    assert m and all(x["source_url"].startswith("https://") and x["period"] and x["value"] > 0 for x in m)
    assert not svc.appraise({"use_type": "residential", "city": "الغردقة", "area_m2": 100}, as_of=AS_OF)["market_indicators"]  # the report covers Greater Cairo
    for lang, title in (("ar", "العرض والطلب"), ("en", "Supply and demand")):
        assert title in llm.write_report(flat, lang)["text"]
    old = {k: v for k, v in flat.items() if k != "market_indicators"}  # stored before contract 1.3
    assert "Supply and demand" not in report.appraisal_report(old, "en")


def test_a_completed_land_sale_in_the_city_comes_before_its_neighbours(svc):
    """Decision 191: one auction in the place itself outranks averages of nearby cities, with a range as wide as land prices really vary."""
    f = svc._land_factor
    assert 1.2 < f < 6
    for city, price in (("الجمالية", 9200), ("شبرا الخيمة", 23500)):
        r = svc.appraise({"use_type": "land", "city": city, "area_m2": 1500}, as_of="2026-12-28")
        v = r["market_value"]
        assert v["status"] == "ok" and v["method"] == "published_prices" and v["confidence"]["level"] == "low"
        assert v["price_per_m2"] == price and v["value_mid"] == price * 1500 and v["comparables_level"] == "area"
        assert v["value_low"] == pytest.approx(price * 1500 / f, abs=1) and v["value_high"] == pytest.approx(price * 1500 * f, abs=1)
        assert [x["price_basis"] for x in v["published_prices"]] == ["realized"] and v["published_prices"][0]["city"] == city
        assert any("مباني" in x["ar"] for x in v["confidence"]["reasons"])
        assert r["rental_value"]["value_mid"] == pytest.approx(0.05 * v["value_mid"], abs=1)


def test_a_land_sale_is_not_used_before_it_happened_or_elsewhere(svc):
    before = svc.appraise({"use_type": "land", "city": "الجمالية", "area_m2": 1500}, as_of="2026-07-01")["market_value"]
    assert all(x["price_basis"] != "realized" for x in before["published_prices"])
    other = svc.appraise({"use_type": "land", "city": "القاهرة الجديدة", "area_m2": 1000}, as_of="2026-12-28")["market_value"]
    assert other["method"] == "hedonic_model" and all(x["price_basis"] != "realized" for x in other["published_prices"])
    held_out = svc.appraise({"use_type": "land", "city": "الإسكندرية", "area_m2": 1000}, as_of="2026-12-28")["market_value"]  # adverts only: its one auction is in the test set
    assert held_out["confidence"]["level"] == "low" and all(x["price_basis"] != "realized" for x in held_out["published_prices"] + held_out["comparables"])


SALES = [{"price": 60_000_000, "area_m2": 600, "date": "2026-10-01"}, {"price": 88_000_000, "area_m2": 800, "date": "2026-06-15"}, {"price": 45_000_000, "area_m2": 500, "date": "2026-11-20"}]
ZAMALEK = {"use_type": "land", "city": "الزمالك", "area_m2": 1000}


def test_the_appraiser_can_supply_land_sales_where_there_are_none(svc):
    assert svc.appraise(ZAMALEK, as_of="2026-12-28")["market_value"]["status"] == "insufficient_data"
    r = svc.appraise(ZAMALEK | {"known_sales": SALES}, as_of="2026-12-28")
    v, f = r["market_value"], svc._land_factor
    json.dumps(r, allow_nan=False)
    assert r["status"] == "ok" and v["data_basis"] == "appraiser_sales" and v["confidence"]["level"] == "low" and v["data_as_of"] == "2026-11-20"
    assert v["price_per_m2"] == 100_000 and v["value_mid"] == 100_000_000  # the median of 100,000, 110,000 and 90,000
    assert v["value_low"] == pytest.approx(1e8 / f, abs=1) and v["value_high"] == pytest.approx(1e8 * f, abs=1)
    assert {x["price_basis"] for x in v["published_prices"]} == {"appraiser"} and "known_sales" not in v["inputs_not_used"]
    assert r["rental_value"]["value_mid"] == pytest.approx(5_000_000, abs=1)
    for lang, word in (("ar", "أدخلها المقيّم"), ("en", "entered by the appraiser")):
        text = llm.write_report(r, lang)["text"]
        assert word in text and "None" not in text and "100,000" in text
    assert "known_sales" not in (appraisal.LOGS / "audit.jsonl").read_text(encoding="utf-8")


def test_known_sales_join_our_auction_once_and_never_move_the_model(svc):
    ask = lambda city, sales: svc.appraise({"use_type": "land", "city": city, "area_m2": 1000, "known_sales": sales}, as_of="2026-12-28")["market_value"]
    v = ask("الجمالية", [{"price": 11_200_000, "area_m2": 1000, "date": "2026-09-01"}])
    assert v["price_per_m2"] == 10_200 and {x["price_basis"] for x in v["published_prices"]} == {"appraiser", "realized"}
    assert len(ask("الجمالية", [{"price": 1783.64 * 9200, "area_m2": 1783.64, "date": "2026-07-22"}])["published_prices"]) == 1
    plain = svc.appraise({"use_type": "land", "city": "القاهرة الجديدة", "area_m2": 1000}, as_of="2026-12-28")["market_value"]
    v = ask("القاهرة الجديدة", SALES)
    assert v["value_mid"] == plain["value_mid"] and v["value_low"] == plain["value_low"] and "known_sales" in v["inputs_not_used"]
    assert any("بيعات المقيّم" in x["ar"] for x in v["confidence"]["reasons"])


def test_far_apart_known_sales_give_no_value(svc):
    v = svc.appraise(ZAMALEK | {"known_sales": [SALES[0], {"price": 1_000_000, "area_m2": 500, "date": "2026-10-01"}]}, as_of="2026-12-28")["market_value"]
    assert v["status"] == "insufficient_data" and any("متباعدة" in x["ar"] for x in v["reasons"])


@pytest.mark.parametrize("bad", ["x", [{"price": 1e6}], [SALES[0] | {"buyer": "x"}], [SALES[0] | {"date": "2027-01-01"}], [SALES[0] | {"date": "2020-01-01"}], [SALES[0] | {"date": 5}],
                                 [SALES[0] | {"price": 100_000}, SALES[1] | {"price": 5}], [SALES[0], SALES[0]], [SALES[0]] * 11, [SALES[0] | {"price": float("nan")}]])
def test_bad_known_sales_are_refused(svc, bad):
    with pytest.raises(InvalidProperty):
        svc.appraise(ZAMALEK | {"known_sales": bad}, as_of="2026-12-28")


def test_known_sales_are_for_land(svc):
    with pytest.raises(InvalidProperty):
        svc.appraise(FLAT | {"known_sales": SALES}, as_of="2026-12-28")


@pytest.mark.parametrize("city, area, price", [("الأقصر", 384, 8260), ("بني سويف", 540, 12010), ("الفيوم الجديدة", 48, 32345), ("الفيوم الجديدة", 648, 11090)])
def test_a_factory_in_upper_egypt_uses_the_official_offer_of_its_own_size(svc, city, area, price):
    v = svc.appraise({"use_type": "industrial", "city": city, "area_m2": area})["market_value"]
    assert (v["status"], v["method"], v["confidence"]["level"]) == ("ok", "published_prices", "low")
    assert v["value_mid"] == pytest.approx(price * area)
    assert any("official offer price" in r["en"] for r in v["confidence"]["reasons"])


def test_factory_land_uses_the_industrial_tariff_only(svc):
    """Shops and flats pay many times the factory price for a plot in the same city, so neither may set the other's value."""
    ask = lambda city, use: svc.appraise({"use_type": "land", "city": city, "area_m2": 3000, "subtype": use}, as_of="2026-12-28")
    for city, price in (("بدر", 3695), ("برج العرب الجديدة", 2440)):
        factory, shop = ask(city, "صناعي")["market_value"], ask(city, "تجاري")["market_value"]
        assert factory["method"] == "published_prices" and factory["price_per_m2"] == price
        assert shop["method"] == "hedonic_model" and shop["price_per_m2"] > 2 * price
        assert not any("industrial" in (x["note"] or "") for x in shop["published_prices"])
    none = ask("الزمالك", "صناعي")["market_value"]
    assert none["status"] == "insufficient_data"


def test_a_usufruct_fee_counts_for_its_own_activity_only(svc):
    ask = lambda use: svc.appraise({"use_type": "land", "city": "حدائق أكتوبر", "area_m2": 16000, "subtype": use}, as_of="2026-12-28")["rental_value"]
    club, shop = ask("نادي"), ask("تجاري")
    assert club["method"] == "published_prices" and club["price_per_m2"] == 29  # EGP 478,674 a year for 16,506 m2
    assert shop["method"] == "yield" and shop["price_per_m2"] > 10 * club["price_per_m2"]


def test_a_detail_moves_the_price_only_where_enough_adverts_state_it(svc):
    office = {"use_type": "office", "city": "القاهرة الجديدة", "area_m2": 120, "subtype": "مكتب"}
    plain, stated = (svc.appraise(p, as_of=AS_OF)["market_value"] for p in (office, office | {"floor": 3, "view": "garden"}))
    assert plain["value_mid"] == stated["value_mid"] and {"floor", "view"} <= set(stated["inputs_not_used"])
    home = {"use_type": "residential", "city": "القاهرة الجديدة", "area_m2": 150, "subtype": "شقة", "rooms": 3, "bathrooms": 2}
    ground, fifth = (svc.appraise(home | {"floor": f}, as_of=AS_OF)["market_value"] for f in (0, 5))
    assert ground["value_mid"] != fifth["value_mid"] and "floor" not in ground["inputs_not_used"]


def test_an_estimate_outside_the_completed_auctions_says_so(svc):
    says = lambda use, city: any("المزادات الفعلية" in x["ar"] for x in svc.appraise({"use_type": use, "city": city, "area_m2": 45}, as_of=AS_OF)["market_value"]["confidence"]["reasons"])
    assert says("office", "بدر") and not says("commercial", "العاشر من رمضان") and not says("office", "الإسكندرية")  # no auctions there


def test_a_plot_that_names_its_district_is_priced_there(svc):
    a, b = (svc.appraise({"use_type": "land", "city": "الإسكندرية", "area_m2": 1000, **d}, as_of="2026-12-28")["market_value"] for d in ({}, {"district": "Miami"}))
    assert a["status"] == b["status"] == "ok" and a["value_mid"] != b["value_mid"]
    assert any("وسط إعلانات المنطقة" in x["ar"] for x in b["confidence"]["reasons"])


def test_rent_of_a_town_without_rents_comes_from_its_own_sale_value(svc):
    """Rents of dearer cities nearby were about twice the real ones in the old districts."""
    r = svc.appraise({"use_type": "residential", "subtype": "شقة", "city": "الزيتون", "area_m2": 100}, as_of=AS_OF)
    sale, rent = r["market_value"], r["rental_value"]
    assert sale["method"] == "hedonic_model" and rent["method"] == "yield" and rent["confidence"]["level"] == "low"
    assert rent["value_mid"] < 0.07 * sale["value_mid"]


def test_value_resting_on_dearer_districts_says_so(svc):
    v = svc.appraise({"use_type": "residential", "subtype": "شقة", "city": "إمبابة", "area_m2": 100}, as_of=AS_OF)["market_value"]
    if v["comparables_level"] == "neighbours":
        assert any("20%" in x["ar"] for x in v["confidence"]["reasons"])


def test_an_old_district_with_few_prices_leans_on_them(svc):
    """One to four prices of its own move the figure towards them; other places and districts with many prices are left alone."""
    eng, home = svc.eng, {"use_type": "residential", "subtype": "شقة", "area_m2": 100}
    moved = lambda city: [x["ar"] for x in eng.valuate({**home, "deal_type": "sale", "city": city}, as_of=AS_OF)["confidence"]["reasons"] if "اتظبط عليها" in x["ar"]]
    assert moved("بولاق الدكرور") and moved("المرج")
    assert not moved("مدينة نصر") and not moved("البساتين") and not moved("السويس") and not moved("القاهرة الجديدة")
    ctx, m, at = eng.contexts["residential_sale"], eng.models["residential_sale"], eng.contexts["residential_sale"].df.listing_date.max()
    s = eng._subject({**home, "deal_type": "sale", "city": "بولاق الدكرور"})
    own = ctx.df[ctx.df.city == "بولاق الدكرور"].price_per_m2.median()
    raw = float(m.predict_mid(pd.DataFrame([{**s, "listing_date": at}]), ctx)[0])
    factor, n = eng._own_level(s, m, ctx, at)
    assert 1 <= n <= 4 and own < raw * factor < raw  # between its own price and what the dearer districts say
    assert eng._own_level({**s, "deal_type": "rent"}, m, ctx, at) is None
