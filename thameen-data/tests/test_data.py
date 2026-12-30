import datetime as dt

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from thameen_data import clean as cl
from thameen_data import pipeline, synthetic
from thameen_data.config import USE_TYPES
from thameen_data.places import REF, Places, normalize

TODAY = pd.Timestamp("2026-12-23")
RATES = pd.DataFrame({"valid_from": pd.to_datetime(["2026-02-12", "2026-11-01"]), "main_operation_rate": [0.195, 0.205]})
OK_URL = "https://www.osoulmisrmagazine.com/1"


@pytest.fixture(scope="module")
def places():
    return Places()


def raw(*rows):
    base = dict(source_url=OK_URL, listing_date="2026-12-01", deal_type="sale", price_basis="asking",
                price_egp="1000000", use_type="residential", area_m2="100", city="الشروق")
    return cl.standardize_columns(pd.DataFrame([{**base, **r} for r in rows]))


def run_clean(places, *rows):
    return cl.clean(raw(*rows), places, RATES, cl.load_sources(), TODAY)


@pytest.mark.parametrize("value,expected", [
    ("2.5 مليون", 2.5e6), ("٢٫٥ مليون جنيه", 2.5e6), ("900 ألف", 9e5), ("1,200,000", 1.2e6), ("١٢٠ م٢", 120),
    ("2 فدان", 8401.66), (75, 75)])
def test_parse_number(value, expected):
    assert cl.parse_number(value) == pytest.approx(expected)


def test_parse_number_missing():
    assert np.isnan(cl.parse_number("اتصل بنا")) and np.isnan(cl.parse_number(None))


@pytest.mark.parametrize("name,city", [
    ("التجمع الخامس", "القاهرة الجديدة"), ("التجمع ٥", "القاهرة الجديدة"), ("5th Settlement", "القاهرة الجديدة"),
    ("مدينة الشروق", "الشروق"), ("السادس من اكتوبر", "6 أكتوبر"), ("العبور الجديده", "العبور الجديدة")])
def test_city_aliases(places, name, city):
    assert places.city(name) == city


def test_aliases_never_point_to_two_cities():
    df = pd.read_csv(cl.REF / "cities.csv", encoding="utf-8-sig")
    owner = {}
    for r in df.itertuples():
        for a in {normalize(x) for x in [r.city, *str(r.aliases).split(";")]} - {"", "nan"}:
            assert owner.setdefault(a, r.city) == r.city, a


def test_present_value():
    assert cl.present_value(1000, 1000, 5, 0.2) == pytest.approx(1000)
    assert cl.present_value(1300, 100, 1, 0.0) == pytest.approx(1300)
    r = 1.205 ** (1 / 12) - 1
    assert cl.present_value(1300, 100, 1, 0.205) == pytest.approx(100 + sum(100 / (1 + r) ** k for k in range(1, 13)))


def test_rate_by_date():
    assert cl.rate_on(pd.Timestamp("2026-10-31"), RATES) == (0.195, True)
    assert cl.rate_on(pd.Timestamp("2026-11-01"), RATES) == (0.205, True)
    assert cl.rate_on(pd.Timestamp("2025-01-01"), RATES) == (0.195, False)


@pytest.mark.parametrize("url,accepted", [
    (OK_URL, True), ("https://www.propertyfinder.eg/x", False), ("https://aqarmap.com.eg/x", False),
    ("https://www.ida.gov.eg/x", False), ("https://unknown.example/x", False), (None, False)])
def test_only_allowed_sources(places, url, accepted):
    good, bad = run_clean(places, {"source_url": url})
    assert (len(good), len(bad)) == ((1, 0) if accepted else (0, 1))


@pytest.mark.parametrize("change", [
    {"city": "مدينة خيالية"}, {"area_m2": "0"}, {"price_egp": "-5"}, {"use_type": "castle"},
    {"listing_date": "2027-05-01"}, {"payment_type": "تقسيط"},
    {"payment_type": "تقسيط", "down_payment": "2000000", "installment_years": "5"}])
def test_invalid_rows_are_rejected_with_reason(places, change):
    good, bad = run_clean(places, change)
    assert good.empty and bad.reason.iloc[0]


def test_personal_data_is_removed(places):
    df = pd.DataFrame([{"الرابط": OK_URL, "تاريخ الإعلان": "2026-12-01", "نوع العملية": "بيع", "نوع السعر": "إعلان",
                        "السعر": "3 مليون", "نوع الاستخدام": "سكني", "المساحة": "١٥٠", "المدينة": "التجمع الخامس",
                        "اسم المعلن": "شخص ما", "الموبايل": "01012345678",
                        "الوصف": "للتواصل ٠١٠ ١٢٣٤ ٥٦٧٨ أو +20 101 234 5678 أو a.b@mail.com"}])
    std = cl.standardize_columns(df)
    assert "شخص ما" not in std.astype(str).to_string()
    good, _ = cl.clean(std, places, RATES, cl.load_sources(), TODAY)
    d = good.description.iloc[0]
    assert d.count("[removed]") == 3 and "5678" not in d
    assert good.price_per_m2.iloc[0] == pytest.approx(20000)


def test_duplicates(places):
    a = {"district": "الحي الأول", "description": "شقة 3 غرف بحري"}
    good, _ = run_clean(places, a, {**a, "price_egp": "1010000", "listing_date": "2026-12-10"},
                        {**a, "price_egp": "1200000"}, {**a, "district": "الحي التاسع", "description": "دوبلكس بحديقة"})
    drop = cl.find_duplicates(good)
    assert len(drop) == 1
    assert good[good.id.isin(drop)].listing_date.iloc[0] == pd.Timestamp("2026-12-01")  # the older copy goes


def test_plots_of_one_notice_are_not_duplicates(places):
    a = {"price_basis": "gov_offer", "use_type": "land", "district": "نفس المنطقة"}
    good, _ = run_clean(places, {**a, "area_m2": "100"}, {**a, "area_m2": "101"})
    assert len(good) == 2 and not cl.find_duplicates(good)


def test_outlier_is_flagged_not_deleted(places):
    good, _ = run_clean(places, *[{"price_egp": str(1e6 + i * 1e4)} for i in range(15)], {"price_egp": "90000000"})
    out = cl.add_quality_flags(good)
    assert len(out) == 16 and out[out.quality_flag.str.contains("price_outlier")].price_egp.tolist() == [9e7]


def test_real_price_is_not_judged_by_synthetic_rows(places):
    good, _ = run_clean(places, {"price_egp": "9000000"}, *[
        {"source_url": f"synthetic:{i}", "is_synthetic": True, "price_egp": str(1e6 + i * 1e4)} for i in range(15)])
    assert (cl.add_quality_flags(good).quality_flag == "").all()


def test_synthetic_is_reproducible_and_complete(places):
    a, b = synthetic.generate(places, 1500), synthetic.generate(places, 1500)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.use_type) == set(USE_TYPES) and a.is_synthetic.all()
    assert set(a.groupby("use_type").deal_type.nunique()) == {2}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    (d / "inbox").mkdir()
    kw = dict(url=f"sqlite:///{(d / 't.db').as_posix()}", n_synthetic=400, inbox=d / "inbox", out=d, test_dir=d)
    first = pipeline.run(today="2026-12-23", **kw)
    second = pipeline.run(today="2026-12-24", **kw)
    return kw, first, second


def test_daily_run_is_idempotent(built):
    _, first, second = built
    assert first["rows_new"] == first["rows_total"] > 400
    assert (second["rows_new"], second["rows_removed"]) == (0, 0)


def test_test_set_is_real_and_never_trained_on(built):
    kw, *_ = built
    e = create_engine(kw["url"])
    df, train = pd.read_sql("SELECT * FROM listings", e), pd.read_sql("SELECT * FROM listings_train", e)
    e.dispose()
    test = df[df.is_test == 1]
    assert len(test) >= 15 and not test.is_synthetic.any()
    assert not set(test.id) & set(train.id)
    key = lambda d: set(zip(d.city, d.price_per_m2.round()))
    assert not key(test) & key(train[train.is_synthetic == 0])


def test_failed_run_keeps_previous_data(built, monkeypatch):
    kw, first, _ = built
    monkeypatch.setattr(synthetic, "government_files", lambda df: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        pipeline.run(today="2026-12-25", **kw)
    e = create_engine(kw["url"])
    with e.connect() as c:
        assert c.execute(text("SELECT count(*) FROM listings")).scalar() == first["rows_total"]
    e.dispose()


def test_openaq_marks_old_readings(monkeypatch, tmp_path):
    from thameen_data import openaq
    now = pd.Timestamp.now(tz="UTC")
    loc = {"id": 1, "name": "x", "coordinates": {"latitude": 30, "longitude": 31}, "provider": {"name": "p"},
           "sensors": [{"id": 7, "parameter": {"name": "pm25", "units": "ug"}}, {"id": 8, "parameter": {"name": "pm1", "units": "ug"}}]}
    latest = [{"sensorsId": 7, "value": 1, "datetime": {"utc": now.isoformat()}},
              {"sensorsId": 8, "value": 2, "datetime": {"utc": "2023-09-25T15:00:00Z"}}]

    class Reply:
        def __init__(self, r): self.r = r
        def raise_for_status(self): pass
        def json(self): return {"results": self.r}

    monkeypatch.setenv("OPENAQ_API_KEY", "test")
    monkeypatch.setattr(openaq.time, "sleep", lambda s: None)
    monkeypatch.setattr(openaq.requests.Session, "get",
                        lambda self, url, **k: Reply(latest if url.endswith("/latest") else [loc]))
    assert openaq.fetch(tmp_path / "a.csv").is_recent.tolist() == [True, False]


@pytest.mark.parametrize("name", ["price_ranges.csv", "gov_rents.csv"])
def test_published_ranges_are_consistent(places, name):
    df = pd.read_csv(REF / name, encoding="utf-8-sig", parse_dates=["date"])
    assert df.city.map(places.city).eq(df.city).all()
    assert {cl.source_status(u, cl.load_sources())[1] for u in df.source_url} == {"allowed"}
    for lo, hi in [c for c in (("ppm2_min", "ppm2_max"), ("area_min", "area_max"), ("rent_min", "rent_max")) if c[0] in df]:
        assert not (df[lo] > df[hi]).any()
    if name == "gov_rents.csv":  # the notice prints the deposit as three months of rent
        for s in ("min", "max"):
            assert (df[f"rent_{s}"] * 3 - df[f"deposit_{s}"]).abs().max() <= 1.01


def test_a_plot_is_listed_once():
    # The authority re-offers unsold plots every month. The same plot twice could sit in both train and test.
    df = pd.read_csv(REF / "gov_offers.csv", encoding="utf-8-sig")
    land = df[df.use_type == "land"]
    assert land.groupby(["city", "area_m2"]).listing_date.nunique().max() == 1
    assert not land.duplicated(["city", "area_m2", "price_per_m2"]).any()


def test_reference_coordinates_and_housing(places):
    df = pd.read_csv(REF / "cities.csv", encoding="utf-8-sig").dropna(subset=["lat"])
    assert df.coord_source.str.startswith("https://www.openstreetmap.org/").all()
    assert df.lat.between(22, 32).all() and df.lon.between(25, 37).all()
    assert set(df.city) <= set(places.coords)
    h = pd.read_csv(REF / "housing_indicators.csv", encoding="utf-8-sig")
    assert not h.duplicated(["area", "indicator"]).any()
    assert {cl.source_status(u, cl.load_sources())[1] for u in h.source_url} == {"allowed"}
    assert h[h.indicator.str.contains("منفذ$")].value.sum() == 66464  # published total


def test_adverts_of_one_unit_stay_on_one_side():
    df = pd.DataFrame({"city": "x", "district": "d", "compound": [f"c{i // 3}" for i in range(900)], "subtype": "s", "rooms": 3,
                       "area_m2": 100.0, "price_per_m2": range(1, 901), "price_basis": "asking", "is_synthetic": False})
    out = cl.mark_test_set(df)
    assert out.groupby("compound").is_test.nunique().max() == 1 and 0.08 < out.is_test.mean() < 0.25


def test_same_size_and_price_in_another_compound_is_not_a_duplicate(places):
    good, _ = run_clean(places, {"compound": "Mivida", "district": "5th Settlement Compounds", "source_url": OK_URL},
                        {"compound": "Hyde Park", "district": "5th Settlement Compounds", "source_url": OK_URL + "2"},
                        {"compound": "Mivida", "district": "5th Settlement Compounds", "source_url": OK_URL + "3"})
    assert len(cl.find_duplicates(good)) == 1


def test_an_advert_without_a_district_does_not_remove_one_from_another_site(places):
    other = "https://aqaryamasr.com/realestate/1"
    named, vague = {"district": "Smouha", "source_url": OK_URL}, {"source_url": other}
    good, bad = run_clean(places, named, vague)
    assert bad.empty and not cl.find_duplicates(good)
    good, _ = run_clean(places, named, {**named, "source_url": other})
    assert len(cl.find_duplicates(good)) == 1


def test_developer_prices_are_sourced(places):
    df = pd.read_csv(REF / "developer_prices.csv", encoding="utf-8-sig", parse_dates=["date"])
    assert df.city.map(places.city).eq(df.city).all()
    assert {cl.source_status(u, cl.load_sources())[1] for u in df.source_url} == {"allowed"}
    assert not df.duplicated(["project", "period"]).any() and df.avg_price_m2.gt(0).all() and df.page.gt(0).all()


@pytest.fixture(scope="module")
def judge():
    import importlib.util
    spec = importlib.util.spec_from_file_location("advert_details", REF.parents[1] / "tools/advert_details.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def run(text, **k):
        row = dict(text=text, deal_type="sale", use_type="residential", payment_type="cash", pay="cash", area_m2=150.0, price_egp=6_000_000.0, city="القاهرة الجديدة", amenities=None) | k
        return m.judge(pd.Series(row))
    return run


@pytest.mark.parametrize("text, extra, why", [
    ("Apartment 150 m, ready, price 6,000,000", {}, None),
    ("Apartment 150 m, 6 million down payment and the rest over 6 years", {}, "price over years or a down payment"),
    ("شقة ١٥٠ م مقدم ٦ مليون والباقي على ٥ سنين", {}, "price over years or a down payment"),
    ("Apartment 90 m, price 6,000,000", {}, "text states another area"),
    ("Apartment 150 m, cash 3,500,000", {}, "text states another price"),
    ("Apartment 150 m. Call 01012345678", {}, None),  # a phone number is not a price
    ("Chalet for rent, 5000 per day", {"deal_type": "rent"}, "rent per day"),
    ("Industrial land for sale", {"use_type": "industrial"}, "title names another kind of property"),
    ("Factory for sale", {"use_type": "industrial"}, None),
    ("Store for rent, logistics", {"use_type": "industrial", "deal_type": "rent"}, None),  # a store room
    ("فرصة مخزن بدروم علي شارع 60م", {"use_type": "industrial"}, None),  # the width of the street
    ("Office 150 m in Top 90 Building + VIP parking", {"use_type": "office"}, None),
    ("Shop at Sway Mall for sale, frontage 12 m", {"use_type": "commercial"}, None),
    ("Shop 110 m + 40 m basement", {"use_type": "commercial"}, None),
    ("شقة 150 م خالصة بدون أقساط", {}, None),
    ("Apartment 150 m by a company with more than 25 years of experience, all dues paid", {}, None),
    ("Apartment 150 m, 6,000,000 cash, remaining balance: 892,000", {}, "price over years or a down payment"),
    ("مكتب للبيع", {"use_type": "commercial"}, "title names another kind of property"),
    ("Office in New Capital", {"use_type": "office"}, "title names another town"),
])
def test_an_advert_is_checked_against_its_own_words(judge, text, extra, why):
    assert judge(text, **extra)[0] == why


def test_details_come_from_the_advert(judge):
    assert judge("شقة 150 م الدور الثالث سوبر لوكس فيو جاردن")[1:4] == (3, "full", "garden")
    assert judge("Ground floor 150 m + garden 60 m, semi finished, sea view")[1:] == (0, "semi", "water", 60)


def test_a_place_without_a_point_gets_the_middle_of_its_adverts():
    """Plots in Haram and Maadi had no point, so the land model could not see the home prices around them."""
    p = Places()
    assert 29.95 < p.coords["الهرم"][0] < 30.03 and 31.1 < p.coords["الهرم"][1] < 31.2 and "الساحل الشمالي" not in p.coords
    lat, lon = p.district_point("الإسكندرية", "Miami")
    assert 31.25 < lat < 31.28 and 29.97 < lon < 30.02 and p.district_point("الإسكندرية", None) is None
