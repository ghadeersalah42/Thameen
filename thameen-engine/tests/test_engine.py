import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from thameen_engine import comparables, engine, income, llm, report
from thameen_engine.data import load_test, load_training
from thameen_engine.metrics import psi, ratio_study
from thameen_engine.model import Markets, PriceContext, conformal_shift, price_group
from thameen_engine.train import folds, subset

AS_OF = "2026-12-24"
CONTRACT = {"value_low", "value_mid", "value_high", "price_per_m2", "confidence", "top_factors", "comparables", "model_version", "data_as_of", "status"}


@pytest.fixture(scope="module")
def eng():
    return engine.Engine()


@pytest.fixture(scope="module")
def land(eng):
    return eng.valuate({"use_type": "land", "city": "بدر", "area_m2": 2000, "subtype": "تجاري إداري"}, as_of=AS_OF)


def test_ratio_study_by_hand():
    s = ratio_study([90, 100, 110, 120, 80], [100] * 5)
    assert s["median_ratio"] == 1.0 and s["cod"] == pytest.approx(12.0) and s["prd"] == pytest.approx(1.0)
    assert s["within_10pct"] == pytest.approx(0.6) and all(s["passes"].values())
    assert ratio_study([1, 2], [1, 2]) == {"n": 2, "measurable": False}


def test_prd_detects_undervalued_expensive_property():
    assert ratio_study([100, 100, 100, 100, 700], [100, 100, 100, 100, 1000])["prd"] > 1.03


def test_psi():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x) == pytest.approx(0) and psi(x, x + 2) > 0.25


def test_conformal_shift_reaches_target():
    scores = np.arange(100.0)
    assert (scores <= conformal_shift(scores)).mean() >= 0.80


def test_test_set_never_reaches_training_or_comparables(eng):
    held = set(load_test().id)
    assert held and not held & set(load_training().id) and not held & set(eng.rows.id)


def test_real_and_synthetic_never_mixed(eng):
    for name in eng.models:
        d, basis = subset(eng.rows, *name.rsplit("_", 1))
        assert d.is_synthetic.nunique() == 1 and d.is_synthetic.iloc[0] == (basis == "synthetic") and basis == eng.meta["models"][name]["basis"]


def test_folds_do_not_leak(eng):
    d = subset(eng.rows, "land", "sale")[0].reset_index(drop=True)
    for tr, te in folds(d, "new_area"):
        assert not set(d.city[tr]) & set(d.city[te])
    for tr, te in folds(d, "new_notice"):
        assert not set(d.source_url[tr]) & set(d.source_url[te])
    for tr, te in folds(d, "time"):
        assert d.listing_date[tr].max() < d.listing_date[te].min()


def test_own_price_is_not_in_own_features():
    d = pd.DataFrame({"city": ["a", "a", "b"], "price_per_m2": [100.0, 200.0, 50.0], "subtype": ["x"] * 3, "listing_date": pd.to_datetime(["2026-01-01"] * 3)})
    ctx = PriceContext(d)
    for c in (ctx, clean := PriceContext(d)):
        c.part = pd.Series(["0", "1", "2"])
    before = clean.features(d, own=True)
    ctx.resid = ctx.resid + np.array([5, 0, 0])  # change only row 0's own price signal; nothing is cached yet
    assert ctx.features(d, own=True).zone_level[0] == before.zone_level[0]
    assert ctx.features(d, own=True).zone_level[1] != before.zone_level[1]


def test_nearby_markets_never_show_a_row_its_own_market(eng):
    d = subset(eng.rows, "office", "sale")[0]
    real = eng.rows[~eng.rows.is_synthetic]
    q, dearer = d.head(50).reset_index(drop=True), real.copy()
    dearer.loc[(dearer.use_type == "office") & (dearer.deal_type == "sale"), "price_per_m2"] *= np.linspace(1, 9, len(d))
    now, moved = (Markets(r).features(q, "office_sale") for r in (real, dearer))
    pd.testing.assert_frame_equal(now, moved)  # changing office sale prices changes nothing an office sale sees
    assert not any("office_sale" in c for c in now) and now.near_office_rent.notna().any()
    far = q.assign(lat=23.0, lon=26.0)  # empty desert: no neighbour within reach, and no point at all
    assert Markets(real).features(far, "office_sale").near_residential_sale.isna().all()
    assert Markets(real).features(q.assign(lat=np.nan), "office_sale").isna().all().all()


def test_recent_window_ignores_the_future():
    d = pd.DataFrame({"city": ["a"] * 3, "price_per_m2": [100.0, 200.0, 300.0], "subtype": ["x"] * 3, "listing_date": pd.to_datetime(["2026-01-01", "2026-05-01", "2026-05-20"])})
    q = d.iloc[[1]].reset_index(drop=True)
    assert PriceContext(d).features(q).zone_30d[0] == pytest.approx(PriceContext(d).resid[1] / 3)


def test_land_estimate_contract(land):
    assert CONTRACT <= set(land) and land["status"] == "ok" and land["data_basis"] == "real"
    assert 0 < land["value_low"] <= land["value_mid"] <= land["value_high"]
    assert land["value_mid"] == pytest.approx(land["price_per_m2"] * 2000, rel=1e-3)
    assert 3 <= len(land["comparables"]) <= 5 and all(c["source_url"].startswith("http") for c in land["comparables"])
    assert len(land["top_factors"]) == 5 and all(f["name"]["ar"] and f["name"]["en"] for f in land["top_factors"])
    assert land["confidence"]["level"] in ("low", "medium") and land["confidence"]["reasons"]
    json.dumps(land, allow_nan=False)


@pytest.mark.parametrize("use, deal", [("hotel", "sale"), ("hotel", "rent"), ("land", "rent")])  # the types with no real prices of their own
def test_no_invented_price_without_real_data(eng, use, deal):
    p = {"use_type": use, "deal_type": deal, "city": "القاهرة الجديدة", "area_m2": 120}
    r = eng.valuate(p, as_of=AS_OF)
    assert r["status"] == "insufficient_data" and r["value_mid"] is None and r["reasons"]
    demo = eng.valuate(p, as_of=AS_OF, allow_synthetic=True)
    assert demo["status"] == "ok" and demo["data_basis"] == "synthetic" and demo["confidence"]["level"] == "low"
    assert "تجريبية" in report.template_report(demo) and "synthetic" in report.template_report(demo, "en")


@pytest.fixture(scope="module")
def flat(eng):
    return eng.valuate({"use_type": "residential", "city": "التجمع الخامس", "compound": "mivida", "area_m2": 150, "subtype": "شقة", "rooms": 3}, as_of=AS_OF)


def test_residential_estimate_says_it_rests_on_asking_prices(flat):
    assert flat["status"] == "ok" and flat["data_basis"] == "real" and flat["value_low"] <= flat["value_mid"] <= flat["value_high"]
    assert {c["price_basis"] for c in flat["comparables"]} == {"asking"} and flat["confidence"]["level"] != "high"
    assert any("معلنة" in r["ar"] for r in flat["confidence"]["reasons"]) and "معلنة" in report.template_report(flat)
    json.dumps(flat, allow_nan=False)


def test_typical_units_are_priced_near_their_compound(eng):
    d = subset(eng.rows, "residential", "sale")[0]
    d = d[(d.subtype == "شقة") & (d.collected_at.astype(str).str[:4] == "2026")]
    ratios = []
    for (city, compound), g in sorted(d.groupby(["city", "compound"]), key=lambda x: -len(x[1]))[:25]:
        r = eng.valuate({"use_type": "residential", "city": city, "compound": compound, "subtype": "شقة",
                         "area_m2": g.area_m2.median(), "rooms": g.rooms.median(), "bathrooms": g.bathrooms.median()}, as_of=AS_OF)
        ratios.append(r["price_per_m2"] / g.price_per_m2.median())
    assert 0.9 < np.median(ratios) < 1.1 and np.mean(np.abs(np.log(ratios)) < 0.25) > 0.8, np.round(ratios, 2)


def test_old_adverts_are_dated_not_projected(eng, flat):
    assert flat["data_as_of"] >= "2026-12-01"  # homes have December adverts; offices to let stop at 19 February
    p = {"use_type": "office", "deal_type": "rent", "city": "القاهرة الجديدة", "area_m2": 120, "subtype": "مكتب إداري"}
    r = eng.valuate(p, as_of=AS_OF)
    assert r["data_as_of"] == "2026-02-19" and any("2026-02-19" in x["ar"] for x in r["confidence"]["reasons"])
    assert eng.valuate(p, as_of="2026-02-19")["value_mid"] == r["value_mid"]


def test_residential_rent_is_monthly_and_far_below_sale(eng, flat):
    r = eng.valuate({"use_type": "residential", "deal_type": "rent", "city": "القاهرة الجديدة", "compound": "Mivida", "area_m2": 150, "subtype": "شقة", "rooms": 3}, as_of=AS_OF)
    assert r["status"] == "ok" and r["period"] == "month" and r["value_mid"] * 50 < flat["value_mid"]


def test_compound_changes_the_price_and_gives_the_location(eng, flat):
    near = flat["comparables"]  # The Boulevard is advertised at the same point as Mivida, so it may come first
    assert "Mivida" in {c["compound"] for c in near} and max(c["distance_km"] for c in near) < 1 and flat["comparables_level"] == "h3"
    assert "Mivida" in eng.compounds["القاهرة الجديدة"]
    other = eng.valuate({"use_type": "residential", "city": "القاهرة الجديدة", "area_m2": 150, "subtype": "شقة", "rooms": 3}, as_of=AS_OF)
    assert other["status"] == "ok" and other["value_mid"] != flat["value_mid"]


def test_adverts_of_one_unit_never_cross_folds(eng):
    d = subset(eng.rows, "residential", "rent")[0].reset_index(drop=True)
    unit = price_group(d)
    for tr, te in folds(d, "known_area"):
        assert not set(unit[tr]) & set(unit[te])
    held = load_test()
    held = held[(held.use_type == "residential") & (held.price_basis == "asking")]
    seen = eng.rows[(eng.rows.use_type == "residential") & ~eng.rows.is_synthetic & (eng.rows.price_basis == "asking")]
    assert len(held) > 1000 and not set(price_group(held)) & set(price_group(seen))


def test_a_unit_is_in_one_part_only(eng):
    d = subset(eng.rows, "residential", "rent")[0].reset_index(drop=True)
    assert PriceContext(d).part.groupby(price_group(d)).nunique().max() == 1


def test_real_models_beat_the_simple_rule_in_cross_validation(eng):
    lost = {k for k, i in eng.meta["models"].items() if i["basis"] == "real" and not i["beats_baseline"]}
    assert lost <= {"commercial_rent", "industrial_rent"}  # few adverts; both lose only on compounds never seen before


@pytest.mark.parametrize("use", ["commercial", "industrial"])
@pytest.mark.parametrize("deal", ["sale", "rent"])
def test_weak_models_never_claim_more_than_low_confidence(eng, use, deal):
    r = eng.valuate({"use_type": use, "deal_type": deal, "city": "6 أكتوبر", "area_m2": 300}, as_of="2026-02-20")
    assert r["status"] == "ok" and r["confidence"]["level"] == "low" and any("ضعيف" in x["ar"] for x in r["confidence"]["reasons"])


def test_area_levels_match_a_plain_loop(eng):
    for use, deal in (("land", "sale"), ("residential", "rent")):
        d = subset(eng.rows, use, deal)[0]
        d = d.sample(min(400, len(d)), random_state=0).reset_index(drop=True)
        ctx = PriceContext(d)
        got, part = ctx.features(d, own=True), ctx.part
        for i in range(0, len(d), 7):
            m = (d.city == d.city[i]) & (part != part[i])
            w = m & (d.listing_date <= d.listing_date[i]) & (d.listing_date >= d.listing_date[i] - pd.Timedelta(days=30))
            assert got.zone_level[i] == pytest.approx(ctx.resid[m].sum() / (m.sum() + 2), abs=1e-9)
            assert (np.isnan(got.zone_30d[i]) and not w.any()) or got.zone_30d[i] == pytest.approx(ctx.resid[w].sum() / (w.sum() + 2), abs=1e-9)


def test_fewer_than_three_comparables_gives_reasons(eng):
    saved = eng.rows
    try:
        eng.rows = saved[saved.city != "بدر"]
        eng.rows = eng.rows[~eng.rows.city.isin(["الشروق", "العاشر من رمضان", "العاصمة الإدارية الجديدة", "حدائق العاصمة", "العبور", "القاهرة الجديدة", "العبور الجديدة", "15 مايو", "مصر القديمة"])]
        r = eng.valuate({"use_type": "land", "city": "حدائق العاشر", "area_m2": 1000}, as_of="2025-10-03")
    finally:
        eng.rows = saved
    assert r["status"] == "insufficient_data" and r["value_mid"] is None and r["comparables_level"] == "none"


def test_comparables_widen(eng):
    pool = eng.rows[~eng.rows.is_synthetic]
    s = {"use_type": "land", "deal_type": "sale", "area_m2": 2000, "subtype": "تجاري", "city": "بدر", "lat": 30.13, "lon": 31.74}
    c, level = comparables.find(s, pool, pd.Timestamp(AS_OF))
    assert level == "area" and set(c.city) == {"بدر"} and c.similarity.is_monotonic_decreasing
    c, level = comparables.find(s, pool[pool.city != "بدر"], pd.Timestamp(AS_OF))
    assert level == "neighbours" and (c.distance_km <= 40).all()


def test_no_comparable_from_the_future(eng):
    c, _ = comparables.find({"use_type": "land", "deal_type": "sale", "area_m2": 2000, "subtype": "تجاري", "city": "بدر"}, eng.rows[~eng.rows.is_synthetic], pd.Timestamp("2026-06-01"))
    assert (c.listing_date <= pd.Timestamp("2026-06-01")).all()


@pytest.mark.parametrize("bad", [{"use_type": "castle"}, {"area_m2": 0}, {"area_m2": "abc"}, {"area_m2": float("nan")}, {"city": "باريس"}, {"finishing": "gold"}, {"deal_type": "swap"}])
def test_bad_input_is_refused(eng, bad):
    with pytest.raises(engine.InvalidProperty):
        eng.valuate({"use_type": "land", "city": "بدر", "area_m2": 1000, **bad})


def test_income_by_hand(eng):
    fixed = {"vacancy": 0.10, "expense_ratio": 0.20, "cap_rate": 0.08}
    r = eng.valuate({"use_type": "office", "city": "القاهرة الجديدة", "area_m2": 100, "annual_rent": 1_000_000, "assumptions": fixed})
    assert r["method"] == "income" and r["value_mid"] == 9_000_000 and all(a["status"] == "appraiser" for a in r["assumptions"].values())
    h = eng.valuate({"use_type": "hotel", "city": "القاهرة الجديدة", "area_m2": 9000, "rooms": 100,
                     "assumptions": {"adr": 1000, "occupancy": 0.5, "expense_ratio": 0.5, "cap_rate": 0.10}})
    assert h["value_mid"] == round(100 * 1000 * 0.5 * 365 * 0.5 / 0.10)


def test_income_assumptions_are_shown_with_a_source_or_marked():
    for use in ("office", "commercial", "industrial", "residential", "hotel"):
        for gov in ("القاهرة", "أسوان"):
            for a in income.assumptions(use, gov).values():
                assert a["low"] <= a["mid"] <= a["high"] and (a["source_url"] or a["status"] in ("assumption", "own_data"))
    with pytest.raises(ValueError):
        income.assumptions("office", overrides={"cap_rate": 0})


def test_extraction_rules():
    f = llm.extract_rules("شقة للبيع في القاهرة الجديدة ١٥٠ متر، 3 غرف و2 حمام، الدور التالت، سوبر لوكس، على حديقة، السعر ٤٫٥ مليون جنيه. ت 01012345678")
    assert f == {"use_type": "residential", "deal_type": "sale", "finishing": "luxury", "view": "garden", "area_m2": 150.0, "price_egp": 4.5e6,
                 "rooms": 3.0, "bathrooms": 2.0, "floor": 3.0, "city": "القاهرة الجديدة"}
    assert llm.extract_rules("محل للإيجار في الشروق 40 م2 بـ 25,000 جنيه شهريا") == {
        "use_type": "commercial", "deal_type": "rent", "area_m2": 40.0, "price_egp": 25000.0, "city": "الشروق"}
    assert llm.extract_rules("كلمني للتفاصيل") == {}


class Fake:
    def __init__(self, text):
        self.text, self.prompt = text, None

    def generate(self, prompt, as_json=False):
        self.prompt = prompt
        return self.text


def test_model_output_is_validated_and_contacts_removed():
    c = Fake('{"use_type": "castle", "area_m2": -5, "rooms": 4, "owner": "x"}')
    r = llm.extract("شقة 120 متر في بدر، الغرف: 4 01012345678 a@b.com", c)
    assert r["fields"]["rooms"] == 4 and r["fields"]["area_m2"] == 120 and r["fields"]["use_type"] == "residential" and "owner" not in r["fields"]
    assert "0101" not in c.prompt and "@" not in c.prompt
    assert llm.extract("شقة 120 متر", Fake("not json"))["source"] == "rules"
    made_up = Fake('{"rooms": 4, "price_egp": 5000000, "area_m2": 999, "city": "أسوان"}')  # nothing of this is in the advert, or the advert says otherwise
    assert llm.extract("شقة 120 متر في بدر", made_up)["fields"] == {"use_type": "residential", "area_m2": 120, "city": "بدر"}
    nested = Fake('{"finishing": ["full"], "numbers": {"price_egp": 7500000}}')  # the shape Qwen 2.5 answered with
    assert llm.extract("شقة جاهزة، السعر المطلوب: 7.5", nested)["fields"] == {"use_type": "residential", "finishing": "full", "price_egp": 7500000}
    assert llm.extract_rules("محل على شارع رئيسي")["view"] == "main_road"


def test_report_with_foreign_number_is_rejected(land):
    base = report.template_report(land, "ar")
    assert llm.write_report(land, "ar", Fake(base + "\nالسعر العادل 123456789"))["source"] == "template"
    assert llm.write_report(land, "ar", Fake(base))["source"] == "llm"
    assert llm.write_report(land, "ar", Fake("تقرير بدون أرقام"))["source"] == "template"
    assert report.grounded("٢٬٠٠٠ م²", "2,000 m2")[0] and not report.grounded("2,001", "2,000")[0]


def test_reports_in_both_languages(land):
    for lang in ("ar", "en"):
        t = llm.write_report(land, lang, Fake(None))
        assert t["source"] == "template" and f"{land['value_mid']:,.0f}" in t["text"] and land["model_version"] in t["text"]


def test_audit_log_has_version_and_no_free_text(tmp_path, monkeypatch, eng):
    monkeypatch.setattr(engine, "LOGS", tmp_path)
    monkeypatch.setattr(engine, "_engine", eng)
    engine.valuate({"use_type": "land", "city": "بدر", "area_m2": 1500, "owner": "someone"}, as_of=dt.date(2026, 12, 24))
    line = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8"))
    assert line["model_version"] == eng.version and "owner" not in line["input"]


def test_red_sea_hotels_use_red_sea_rates():
    sea, sinai = income.assumptions("hotel", "البحر الأحمر"), income.assumptions("hotel", "جنوب سيناء")
    assert sea["adr"]["mid"] == 7257 and sea["occupancy"]["mid"] == 0.72 and sea["adr"]["source_url"]
    assert sinai["adr"]["mid"] == 6471 and set(sea) == set(sinai)


def test_missing_location_files_are_reported(monkeypatch, tmp_path):
    from thameen_engine import data
    monkeypatch.setattr(data, "DATA_ROOT", tmp_path)
    data.places.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="osm_places.parquet"):
            data.places()
    finally:
        monkeypatch.undo()
        data.places.cache_clear()


def test_homes_keep_a_yield_when_the_advert_rows_are_removed(monkeypatch):
    t = income._table()
    assert income.assumptions("residential")["cap_rate"]["status"] == "own_data"
    monkeypatch.setattr(income, "_table", lambda: t[~t.status.eq("own_data")])
    for f in (None, "yes", "partly"):
        a = income.assumptions("residential", furnished=f)["cap_rate"]
        assert a["status"] == "published" and a["source_url"] and 0 < a["low"] < a["mid"] < a["high"]


def test_ratio_measures_follow_the_2026_standard():
    from thameen_engine.metrics import trimmed_cod, vei
    q = np.array([.611, .756, .762, .853, .867, .909, .925, .944, 1.014, 1.052, 1.178, 1.367, 1.850, 2.500])  # the standard's own example, Table C.4.2
    cod, share = trimmed_cod(np.r_[q[:12], np.repeat(.93, 20), 9.0])
    assert share == pytest.approx(3 / 33, abs=.07) and cod < 20
    r = np.linspace(1e6, 5e7, 600)
    assert vei(r, r)[0] == pytest.approx(0) and vei(r, r)[1] <= 0 <= vei(r, r)[2]
    assert vei(3e7 + 0.2 * (r - 3e7), r)[2] < -10  # every estimate pulled to the middle: dear homes come out low
    assert vei(r[:19], r[:19]) is None


def test_a_question_without_a_district_takes_the_level_of_similar_adverts(eng):
    ask = lambda **k: eng.valuate({"use_type": "residential", "deal_type": "rent", "city": "القاهرة الجديدة", "area_m2": 150, "subtype": "شقة", "furnished": "no"} | k, as_of="2026-12-28")
    d = eng.contexts["residential_rent"].df
    d = d[(d.city == "القاهرة الجديدة") & (d.subtype == "شقة") & d.area_m2.between(112.5, 199.5) & (d.furnished != "yes")]
    plain = ask()
    assert plain["value_mid"] == pytest.approx(150 * d.price_per_m2.median(), rel=0.01)
    assert plain["value_low"] < plain["value_mid"] < plain["value_high"]
    assert any(f"{len(d)} إعلان" in r["ar"] for r in plain["confidence"]["reasons"])
    assert ask(finishing="luxury")["value_mid"] != plain["value_mid"]  # a detail still counts
    assert not any("مستوى السعر من" in r["ar"] for r in ask(compound="Mivida")["confidence"]["reasons"])


def test_hotel_rates_follow_the_stars_and_the_city():
    rate = lambda gov, city, stars=None: income.assumptions("hotel", gov, None, None, city, stars)["adr"]
    assert rate("القاهرة", "القاهرة الجديدة")["mid"] == 7934 and rate("البحر الأحمر", "الغردقة")["mid"] == 7257  # published averages stay
    three, four, five = (rate("البحر الأحمر", "الغردقة", s) for s in (3, 4, 5))
    assert three["mid"] < four["mid"] < five["mid"] and three["low"] <= three["mid"] <= three["high"] and "3 stars" in three["note"]
    assert rate("الأقصر", "الأقصر")["mid"] < 6471 and "Luxor" in rate("الأقصر", "الأقصر")["note"]
    assert "in Egypt" in rate("سوهاج", "سوهاج الجديدة", 5)["note"]  # too few five-star hotels there
    assert rate("بورسعيد", "بورسعيد")["mid"] == 6471  # no adverts of its own


def test_star_rating_is_for_hotels_only(eng):
    with pytest.raises(engine.InvalidProperty):
        eng.valuate({"use_type": "residential", "city": "القاهرة الجديدة", "area_m2": 100, "star_rating": 4})
    with pytest.raises(engine.InvalidProperty):
        eng.valuate({"use_type": "hotel", "city": "القاهرة الجديدة", "area_m2": 100, "rooms": 20, "star_rating": 7})
    h = [eng.valuate({"use_type": "hotel", "city": "شرم الشيخ", "area_m2": 9000, "rooms": 100, "star_rating": s})["value_mid"] for s in (3, 4, 5)]
    assert h == sorted(h)
