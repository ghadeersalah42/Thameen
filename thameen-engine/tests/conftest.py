"""Tests about advert prices are skipped in a build without the adverts."""
import pytest

from thameen_engine.data import load_training

NEED_ADVERTS = {
    "test_adverts_of_one_unit_never_cross_folds",
    "test_both_values_with_everything_the_guide_asks_for",
    "test_comparables_are_adjusted_by_the_differences",
    "test_compound_changes_the_price_and_gives_the_location",
    "test_fields_without_data_are_declared",
    "test_home_without_a_point_is_priced_like_its_city",
    "test_home_yield_is_measured_and_depends_on_furnishing",
    "test_homes_keep_a_yield_when_the_advert_rows_are_removed",
    "test_neighbours_must_be_alike",
    "test_office_without_a_point_is_near_the_city_median",
    "test_old_adverts_are_dated_not_projected",
    "test_price_map",
    "test_price_trend_is_shown_and_never_moves_the_value",
    "test_rental_value_is_per_year",
    "test_report_covers_what_valuation_standards_ask_for",
    "test_report_follows_the_guide_template",
    "test_residential_estimate_says_it_rests_on_asking_prices",
    "test_residential_rent_is_monthly_and_far_below_sale",
    "test_second_approach_is_a_check_and_never_moves_the_value",
    "test_trends_status_and_lists",
    "test_typical_units_are_priced_near_their_compound",
    "test_weak_models_never_claim_more_than_low_confidence",
}


def pytest_collection_modifyitems(items):
    d = load_training()
    if ((d.price_basis == "asking") & ~d.is_synthetic).any():
        return
    for i in items:
        if i.originalname in NEED_ADVERTS:
            i.add_marker(pytest.mark.skip(reason="needs the advert prices"))
