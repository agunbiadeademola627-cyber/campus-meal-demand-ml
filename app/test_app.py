"""
QA tests for the Campus Meal Demand app.

Run from the repo root:
    pytest app/test_app.py -v
"""
import datetime as dt

import pytest

from app import (build_row, compare_with_plan, flag_list, load_package,
                 predict_demand, validate_inputs)


class FakeModel:
    """A pretend model that always returns the same number (to test the safety limits)."""
    def __init__(self, value):
        self.value = value

    def predict(self, row):
        return [self.value]


# A normal term-time Tuesday lunch
GOOD = dict(
    day=dt.date(2025, 3, 4), meal="Lunch", weather="Clear", temperature=30.0,
    students_present=11800, exam_week=False, public_holiday=False,
    semester_break=False, special_menu=False, days_since_break=40,
    lag_1=7000, lag_7=7100, roll_7=7050,
)


@pytest.fixture(scope="module")
def package():
    return load_package()


# --- the model file ---------------------------------------------------------
def test_model_package_has_model_and_features(package):
    assert "model" in package
    assert "features" in package
    assert len(package["features"]) > 0


# --- building the input row -------------------------------------------------
def test_row_matches_model_columns_exactly(package):
    row = build_row(package["features"], **GOOD)
    assert list(row.columns) == package["features"]
    assert row.shape[0] == 1
    assert not row.isna().any().any()


def test_day_and_meal_one_hot_are_correct(package):
    row = build_row(package["features"], **GOOD)      # 4 March 2025 is a Tuesday
    assert row["day_of_week_Tuesday"].iloc[0] == 1
    assert row["day_of_week_Monday"].iloc[0] == 0
    assert row["meal_type_Lunch"].iloc[0] == 1
    assert row["meal_type_Supper"].iloc[0] == 0
    assert row["weather_Clear"].iloc[0] == 1


def test_weekend_flag(package):
    saturday = dict(GOOD, day=dt.date(2025, 3, 8))
    assert build_row(package["features"], **saturday)["is_weekend"].iloc[0] == 1
    assert build_row(package["features"], **GOOD)["is_weekend"].iloc[0] == 0


def test_semester_break_resets_days_since_break(package):
    on_break = dict(GOOD, semester_break=True, students_present=1000)
    row = build_row(package["features"], **on_break)
    assert row["days_since_break"].iloc[0] == 0
    assert row["first_week_back"].iloc[0] == 0


def test_first_week_back_flag(package):
    back = dict(GOOD, days_since_break=3)
    assert build_row(package["features"], **back)["first_week_back"].iloc[0] == 1


# --- normal predictions -----------------------------------------------------
def test_normal_prediction_is_a_sensible_number(package):
    result = predict_demand(package, **GOOD)
    assert isinstance(result, int)
    assert 0 <= result <= GOOD["students_present"]


def test_break_day_predicts_far_less_than_term_day(package):
    term = predict_demand(package, **GOOD)
    on_break = predict_demand(package, **dict(
        GOOD, semester_break=True, students_present=1000, days_since_break=0,
        lag_1=500, lag_7=500, roll_7=500))
    assert on_break < term


# --- weird model outputs get fixed ------------------------------------------
def test_negative_prediction_is_clipped_to_zero():
    result = predict_demand({"model": FakeModel(-500), "features": ["temperature_c"]}, **GOOD)
    assert result == 0


def test_prediction_cannot_exceed_students_present():
    result = predict_demand({"model": FakeModel(99999), "features": ["temperature_c"]}, **GOOD)
    assert result == GOOD["students_present"]


# --- bad inputs are rejected -------------------------------------------------
@pytest.mark.parametrize("bad", [
    dict(students_present=0),
    dict(students_present=-100),
    dict(students_present=50000),
    dict(temperature=-20),
    dict(temperature=200),
    dict(meal="Brunch"),
    dict(weather="Snowy"),
    dict(days_since_break=-1),
    dict(lag_1=-5),
    dict(lag_7=-5),
    dict(roll_7=-5),
    dict(day="not a date"),
    dict(temperature=None),
])
def test_bad_inputs_raise_an_error(package, bad):
    with pytest.raises(ValueError):
        predict_demand(package, **dict(GOOD, **bad))


# --- warnings (unusual but allowed) ------------------------------------------
def test_conflicting_flags_give_a_warning_not_an_error():
    errors, warnings = validate_inputs(**dict(GOOD, semester_break=True, exam_week=True,
                                              students_present=1000))
    assert errors == []
    assert len(warnings) >= 1


def test_good_input_has_no_errors_or_warnings():
    errors, warnings = validate_inputs(**GOOD)
    assert errors == []
    assert warnings == []


# --- flags (the badges on the result panel) ----------------------------------
FLAG_ARGS = dict(day=dt.date(2025, 3, 4), meal="Lunch", weather="Clear", exam_week=False,
                 public_holiday=False, semester_break=False, special_menu=False,
                 days_since_break=40)


def flag_texts(**changes):
    return [text for text, _ in flag_list(**dict(FLAG_ARGS, **changes))]


def test_plain_weekday_has_only_basic_flags():
    assert flag_texts() == ["Weekday", "Lunch", "☀️ Clear"]


def test_special_days_show_flags():
    texts = flag_texts(exam_week=True, public_holiday=True, special_menu=True)
    assert "Exam week" in texts
    assert "Public holiday" in texts
    assert "Special menu" in texts


def test_weekend_and_rain_flags():
    texts = flag_texts(day=dt.date(2025, 3, 8), weather="Rainy")
    assert "Weekend" in texts
    assert "🌧️ Rainy" in texts


def test_first_week_back_flag_only_outside_a_break():
    assert "First week back" in flag_texts(days_since_break=3)
    assert "First week back" not in flag_texts(days_since_break=3, semester_break=True)
    assert "First week back" not in flag_texts(days_since_break=20)


# --- comparing with the kitchen's plan ---------------------------------------
def test_plan_over_prediction_means_waste():
    result = compare_with_plan(prediction=6000, planned=6600)
    assert result == {"status": "over", "gap": 600, "percent": 10}


def test_plan_under_prediction_means_shortage():
    result = compare_with_plan(prediction=6000, planned=5400)
    assert result["status"] == "short"
    assert result["gap"] == 600


def test_plan_within_two_percent_is_on_target():
    assert compare_with_plan(prediction=6000, planned=6100)["status"] == "match"


def test_plan_comparison_handles_zero_prediction():
    assert compare_with_plan(prediction=0, planned=500)["status"] == "over"


# --- the screen: greying out -------------------------------------------------
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent / "app.py")


def open_app():
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def test_screen_loads_without_errors():
    at = open_app()
    assert not at.exception
    assert len(at.error) == 0


def test_semester_break_greys_out_inputs_that_do_not_apply():
    at = open_app()
    assert at.checkbox(key="exam_on").disabled is False
    at.toggle[0].set_value(True).run()                     # first toggle = semester break
    assert at.checkbox(key="exam_off").disabled is True
    assert at.checkbox(key="special_off").disabled is True
    assert at.number_input(key="dsb_off").disabled is True
    assert not at.exception


def test_breakfast_greys_out_special_menu():
    at = open_app()
    at.radio[0].set_value("Breakfast").run()               # first radio = meal
    assert at.checkbox(key="special_off").disabled is True
    assert at.checkbox(key="exam_on").disabled is False    # exam week still available


def test_kitchen_plan_box_is_greyed_out_until_switched_on():
    at = open_app()
    assert at.number_input(key="planned").disabled is True
    at.toggle[1].set_value(True).run()                     # second toggle = kitchen plan
    assert at.number_input(key="planned").disabled is False


def test_zero_students_shows_an_error_instead_of_a_prediction():
    at = open_app()
    at.number_input(key="students_term").set_value(0).run()
    assert len(at.error) >= 1
    assert not at.exception