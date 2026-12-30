"""Questions a committee may ask on the day: names typed another way, slips of the keyboard, and property we hold no prices for."""
import pytest

from thameen_engine import appraisal
from thameen_engine.data import places
from thameen_engine.engine import InvalidProperty
from thameen_engine.messages import arabic, district_names

AS_OF = "2026-12-24"
FLAT = {"use_type": "residential", "city": "القاهرة الجديدة", "area_m2": 120, "subtype": "شقة", "rooms": 3, "bathrooms": 2}


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    appraisal.LOGS = tmp_path_factory.mktemp("logs")
    return appraisal.Service()


@pytest.fixture(scope="module")
def flat(svc):
    return svc.appraise(FLAT, as_of=AS_OF)


def reasons(v):
    return " ".join(x["ar"] for x in v["confidence"]["reasons"])


def refused(svc, **change):
    with pytest.raises(InvalidProperty) as e:
        svc.appraise({**FLAT, **change}, as_of=AS_OF)
    m = e.value.message
    assert m["en"] == str(e.value) and any("\u0600" <= c <= "\u06ff" for c in m["ar"])
    return m["ar"]


def test_every_governorate_has_a_city_and_its_capital_is_known():
    assert set(places().governorate.values()) >= {"الغربية", "الشرقية", "أسيوط", "سوهاج", "قنا", "كفر الشيخ", "شمال سيناء", "الوادي الجديد", "دمياط", "أسوان"}
    for c in ("طنطا", "الزقازيق", "أسيوط", "Sohag", "دمنهور", "كفر الشيخ", "العريش", "مرسى مطروح", "الخارجة", "الفيوم", "بنها", "شبين الكوم", "دمياط", "أسوان", "قنا"):
        assert places().city(c) in places().coords


def test_a_city_without_prices_answers_with_reasons(svc):
    r = svc.appraise({**FLAT, "city": "المنيا"}, as_of=AS_OF)
    assert r["status"] == "insufficient_data" and r["market_value"]["reasons"] and r["rental_value"]["reasons"]


def test_refusals_say_what_to_write_instead(svc):
    assert "محافظة" in refused(svc, city="الجيزة") and "الإسكندرية" in refused(svc, city="سموحة") and "القايمة" in refused(svc, city="xyz")
    assert refused(svc, city="") == "المدينة مطلوب" and "رقم" in refused(svc, area_m2="120 م")
    assert arabic("known_sales 2: date must be YYYY-MM-DD").startswith("البيعة رقم 2")


def test_impossible_details_are_refused(svc):
    assert "كم" in refused(svc, lat=31.2, lon=29.9)  # a point in Alexandria
    refused(svc, lat=31.47, lon=30.02)               # the two numbers swapped
    refused(svc, floor=50, total_floors=5)
    refused(svc, use_type="hotel", subtype=None, area_m2=50, rooms=200)


def test_a_point_inside_the_city_is_accepted(svc):
    assert svc.appraise({**FLAT, "lat": 30.02, "lon": 31.47}, as_of=AS_OF)["status"] == "ok"


@pytest.mark.parametrize("field,name", [("district", "حي مش موجود"), ("compound", "كمبوند وهمي"), ("subtype", "حاجة غريبة")])
def test_an_unknown_name_is_declared_and_moves_nothing(svc, flat, field, name):
    r = svc.appraise({**FLAT, field: name}, as_of=AS_OF)
    v = r["market_value"]
    assert name in reasons(v) and field in v["inputs_not_used"]
    assert v["value_mid"] == flat["market_value"]["value_mid"]


def test_names_in_arabic_and_english_mean_the_same(svc, flat):
    ar, en = (svc.appraise({**FLAT, "district": d}, as_of=AS_OF)["market_value"] for d in ("الرحاب", "Al Rehab"))
    assert ar["value_mid"] == en["value_mid"] != flat["market_value"]["value_mid"] and ar["area_prices"]["scope"] == "district" and "district" not in ar["inputs_not_used"]
    assert svc.appraise({**FLAT, "subtype": "Apartment"}, as_of=AS_OF)["market_value"]["value_mid"] == flat["market_value"]["value_mid"]
    assert svc.appraise({**FLAT, "governorate": "Cairo"}, as_of=AS_OF)["status"] == "ok"


def test_arabic_district_names_point_to_districts_in_the_adverts(svc):
    for city, name in district_names()[1]:
        assert (city, name.casefold()) in svc.eng.known["district"]
    assert svc.options("الإسكندرية")["district_names_ar"]["Smouha"] == "سموحة"


def test_a_size_outside_the_adverts_is_never_sure(svc):
    for area in (5, 100000):
        v = svc.appraise({**FLAT, "area_m2": area}, as_of=AS_OF)["market_value"]
        assert v["confidence"]["level"] == "low" and "المساحة برّه" in reasons(v)


def test_an_actual_rent_far_from_the_market_is_not_capitalised(svc, flat):
    market = flat["rental_value"]["value_mid"]
    for rent in (1, market / 10, market * 10):
        v = svc.appraise({**FLAT, "annual_rent": rent}, as_of=AS_OF)["market_value"]
        assert v["method"] == "hedonic_model" and v["value_mid"] == flat["market_value"]["value_mid"] and "annual_rent" in v["inputs_not_used"] and "إيجار قديم" in reasons(v)
    v = svc.appraise({**FLAT, "annual_rent": str(market)}, as_of=AS_OF)["market_value"]
    assert v["method"] == "income" and "annual_rent" not in v["inputs_not_used"]


def test_farm_land_is_not_priced_as_building_land(svc):
    p = {"use_type": "land", "city": "السادات", "area_m2": 4200, "subtype": "زراعي"}
    r = svc.appraise(p, as_of=AS_OF)
    assert r["status"] == "insufficient_data" and "زراعية" in r["market_value"]["reasons"][0]["ar"]
    r = svc.appraise({**p, "known_sales": [{"price": 4200000, "area_m2": 4200, "date": "2026-10-01"}]}, as_of=AS_OF)
    assert r["market_value"]["data_basis"] == "appraiser_sales" and r["market_value"]["price_per_m2"] == 1000


def test_a_home_price_derived_from_rent_must_be_plausible(svc):
    r = svc.appraise({**FLAT, "city": "وسط البلد"}, as_of="2026-08-15")  # rents only at that date; sale adverts came later
    assert r["status"] == "partial" and r["market_value"]["value_mid"] is None and r["rental_value"]["status"] == "ok"


def test_a_town_is_not_priced_from_another_governorate_without_evidence(svc):
    for city in ("كفر الشيخ", "ميت غمر"):  # the nearest adverts are in other governorates
        r = svc.appraise({**FLAT, "city": city}, as_of=AS_OF)
        assert r["status"] == "insufficient_data" and "محافظة تانية" in " ".join(x["ar"] for x in r["market_value"]["reasons"])
    assert svc.appraise({**FLAT, "city": "العاشر من رمضان"}, as_of=AS_OF)["market_value"]["status"] == "ok"
