"""
Campus Meal Demand Predictor (Streamlit app).

Run from the repo root:
    streamlit run app/app.py

It loads models/best_meal_model.joblib, a dictionary saved by Member 6 with
  - "model":    the trained model
  - "features": the exact column names/order the model expects
"""
import datetime as dt
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_meal_model.joblib"

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MEALS = ["Breakfast", "Lunch", "Supper"]
WEATHERS = ["Clear", "Cloudy", "Rainy"]
WEATHER_LABELS = {"Clear": "☀️ Clear", "Cloudy": "☁️ Cloudy", "Rainy": "🌧️ Rainy"}
DEFAULT_DEMAND = {"Breakfast": 2500, "Lunch": 7000, "Supper": 6200}   # typical term-time values


# ----------------------------------------------------------------------------
# Logic (kept separate from the screen so test_app.py can check it)
# ----------------------------------------------------------------------------
def load_package(path=MODEL_PATH):
    """Load the saved model package."""
    return joblib.load(path)


def validate_inputs(*, day, meal, weather, temperature, students_present, exam_week,
                    public_holiday, semester_break, special_menu, days_since_break,
                    lag_1, lag_7, roll_7):
    """Return (errors, warnings). Errors block the prediction; warnings do not."""
    errors, warnings = [], []

    if not isinstance(day, dt.date):
        errors.append("Date is not valid.")
    if meal not in MEALS:
        errors.append(f"Meal must be one of {MEALS}.")
    if weather not in WEATHERS:
        errors.append(f"Weather must be one of {WEATHERS}.")
    if temperature is None or not (10 <= temperature <= 45):
        errors.append("Temperature must be between 10 and 45 °C.")
    if students_present is None or students_present <= 0:
        errors.append("Hostel students present must be more than 0.")
    elif students_present > 20000:
        errors.append("Hostel students present looks too high (max 20,000).")
    if days_since_break is None or days_since_break < 0:
        errors.append("Days since break cannot be negative.")
    for label, value in [("Yesterday's demand", lag_1),
                         ("Demand same meal last week", lag_7),
                         ("7-day average demand", roll_7)]:
        if value is None or value < 0:
            errors.append(f"{label} cannot be negative.")

    if not errors:
        if semester_break and exam_week:
            warnings.append("Semester break and exam week are both ticked. That is unusual.")
        if semester_break and students_present > 3000:
            warnings.append("It is a semester break but many students are marked present.")
        if not semester_break and students_present < 3000:
            warnings.append("Few students present on a normal term day. Check the number.")
        for value in (lag_1, lag_7, roll_7):
            if value > students_present:
                warnings.append("A past demand value is higher than students present. Check it.")
                break
    return errors, warnings


def build_row(features, *, day, meal, weather, temperature, students_present, exam_week,
              public_holiday, semester_break, special_menu, days_since_break,
              lag_1, lag_7, roll_7):
    """Turn the form answers into a one-row table with exactly the model's columns."""
    dow = DAYS[day.weekday()]
    days_since = 0 if semester_break else int(days_since_break)

    values = {
        "hostel_students_present": students_present,
        "temperature_c": temperature,
        "exam_week": int(exam_week),
        "public_holiday": int(public_holiday),
        "semester_break": int(semester_break),
        "special_menu": int(special_menu),
        "demand_lag_1": lag_1,
        "demand_lag_7": lag_7,
        "demand_roll_7": roll_7,
        "is_weekend": int(day.weekday() >= 5),
        "month": day.month,
        "days_since_break": days_since,
        "first_week_back": int((not semester_break) and 1 <= days_since <= 7),
        f"day_of_week_{dow}": 1,
        f"meal_type_{meal}": 1,
        f"weather_{weather}": 1,
    }
    row = {col: values.get(col, 0) for col in features}   # unused one-hot columns stay 0
    return pd.DataFrame([row], columns=features)


def predict_demand(package, **inputs):
    """Validate, predict, and keep the answer realistic (never below 0 or above students present)."""
    errors, _ = validate_inputs(**inputs)
    if errors:
        raise ValueError(" ".join(errors))
    row = build_row(package["features"], **inputs)
    raw = float(package["model"].predict(row)[0])
    return int(round(min(max(raw, 0.0), inputs["students_present"])))


def flag_list(*, day, meal, weather, exam_week, public_holiday, semester_break,
              special_menu, days_since_break):
    """Badges for the result panel, as (text, kind). kind: neutral, good, warn or alert."""
    flags = [
        ("Weekend" if day.weekday() >= 5 else "Weekday", "neutral"),
        (meal, "neutral"),
        (WEATHER_LABELS[weather], "warn" if weather == "Rainy" else "neutral"),
    ]
    if semester_break:
        flags.append(("Semester break", "alert"))
    if exam_week:
        flags.append(("Exam week", "warn"))
    if public_holiday:
        flags.append(("Public holiday", "alert"))
    if special_menu:
        flags.append(("Special menu", "good"))
    if (not semester_break) and 1 <= days_since_break <= 7:
        flags.append(("First week back", "alert"))
    return flags


def compare_with_plan(prediction, planned, tolerance=0.02):
    """Compare the kitchen's planned meals with the prediction.

    Returns {"status": "over" | "short" | "match", "gap": meals, "percent": whole number}.
    Within `tolerance` (2%) counts as on target.
    """
    gap = planned - prediction
    percent = round(abs(gap) / max(prediction, 1) * 100)
    if abs(gap) <= tolerance * max(prediction, 1):
        return {"status": "match", "gap": abs(gap), "percent": percent}
    return {"status": "over" if gap > 0 else "short", "gap": abs(gap), "percent": percent}


# ----------------------------------------------------------------------------
# Screen
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&display=swap');

h1, h2, h3, .ticket-number, .plan-verdict {
    font-family: 'Bricolage Grotesque', system-ui, sans-serif !important;
    letter-spacing: -0.01em;
}
.block-container { max-width: 1150px; padding-top: 2.2rem; }

/* The prep ticket: the one memorable element */
.ticket {
    border: 2px dashed #1f9d73;
    border-radius: 4px;
    padding: 1.5rem 1.8rem 1.4rem;
    margin-bottom: 1.1rem;
}
.ticket-label { font-size: 1.15rem; font-weight: 600; opacity: .8; }
.ticket-number {
    font-size: 5.2rem; font-weight: 800; line-height: 1.02;
    color: #1f9d73; margin: .1rem 0 .2rem;
}
.ticket-sub { font-size: 1.05rem; opacity: .85; }
.share-track {
    height: 12px; border-radius: 6px; margin-top: 1.1rem;
    background: rgba(128,128,128,.25); overflow: hidden;
}
.share-fill { height: 100%; background: #1f9d73; }
.share-note { font-size: .95rem; opacity: .8; margin-top: .4rem; }

/* Flags */
.flags { display: flex; flex-wrap: wrap; gap: .5rem; margin: 0 0 1.2rem; }
.flag {
    padding: .3rem .8rem; border-radius: 999px; border: 2px solid;
    font-weight: 700; font-size: .95rem;
}
.flag-neutral { border-color: rgba(128,128,128,.65); }
.flag-good    { border-color: #1f9d73; background: rgba(31,157,115,.16); }
.flag-warn    { border-color: #d99a1e; background: rgba(217,154,30,.2); }
.flag-alert   { border-color: #c8412b; background: rgba(200,65,43,.18); }

/* Kitchen plan verdict */
.plan { border-left: 9px solid; padding: .7rem 1.3rem; margin: 0 0 1.2rem; }
.plan-over  { border-color: #c8412b; }
.plan-short { border-color: #d99a1e; }
.plan-match { border-color: #1f9d73; }
.plan-verdict { font-size: 2.3rem; font-weight: 800; line-height: 1.1; }
.plan-over  .plan-verdict { color: #c8412b; }
.plan-short .plan-verdict { color: #d99a1e; }
.plan-match .plan-verdict { color: #1f9d73; }
.plan-text { opacity: .85; margin-top: .25rem; }
</style>
"""


def gated_checkbox(container, label, disabled, key):
    """A checkbox that greys out (and counts as False) when it doesn't apply."""
    if disabled:
        container.checkbox(label, value=False, disabled=True, key=f"{key}_off")
        return False
    return container.checkbox(label, key=f"{key}_on")


def ticket_html(prediction, meal, day, students_present):
    share = min(prediction / students_present * 100, 100)
    return f"""
    <div class="ticket">
        <div class="ticket-label">Cook for</div>
        <div class="ticket-number">{prediction:,}</div>
        <div class="ticket-sub">meals at {meal.lower()} on {DAYS[day.weekday()]} {day.day} {day.strftime('%B %Y')}</div>
        <div class="share-track"><div class="share-fill" style="width:{share:.0f}%"></div></div>
        <div class="share-note">{share:.0f}% of the {students_present:,} hostel students present</div>
    </div>"""


def plan_html(result):
    gap, percent = f"{result['gap']:,}", result["percent"]
    if result["status"] == "over":
        title, text = f"Over by {gap} meals", f"That is {percent}% more than predicted. Expect leftover food."
    elif result["status"] == "short":
        title, text = f"Short by {gap} meals", f"That is {percent}% less than predicted. Some students may be turned away."
    else:
        title, text = "On target", "The kitchen's plan is within 2% of the prediction."
    return f"""
    <div class="plan plan-{result['status']}">
        <div class="plan-verdict">{title}</div>
        <div class="plan-text">{text}</div>
    </div>"""


def main():
    import streamlit as st

    st.set_page_config(page_title="Campus Meal Demand Predictor", page_icon="🍽️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    @st.cache_resource
    def get_package():
        return load_package()

    st.title("Campus Meal Demand Predictor")
    st.write("How many hostel students will want this meal? Fill in the day on the left "
             "and the prediction updates on the right.")

    try:
        package = get_package()
    except FileNotFoundError:
        st.error("Model file not found. Run `git pull` and check that models/best_meal_model.joblib exists.")
        st.stop()

    left, right = st.columns([5, 4], gap="large")

    # ---------------- inputs ----------------
    with left:
        st.subheader("The meal")
        c1, c2 = st.columns(2)
        day = c1.date_input("Date", value=dt.date.today())
        meal = c2.radio("Meal", MEALS, index=1, horizontal=True)
        semester_break = st.toggle("Semester break (most students are away)")
        mode = "break" if semester_break else "term"

        st.divider()
        st.subheader("What is happening on campus")
        c1, c2, c3 = st.columns(3)
        exam_week = gated_checkbox(c1, "Exam week", semester_break, "exam")
        public_holiday = c2.checkbox("Public holiday")
        special_menu = gated_checkbox(c3, "Special menu", semester_break or meal == "Breakfast", "special")

        if semester_break:
            days_since_break = st.number_input("Days since students came back", value=0,
                                               disabled=True, key="dsb_off")
            st.caption("Exam week, special menu and days since students came back are greyed out "
                       "because they do not apply during a break.")
        else:
            days_since_break = st.number_input("Days since students came back from the last break",
                                               min_value=0, value=30, step=1, key="dsb_on")
            if meal == "Breakfast":
                st.caption("Special menu is greyed out because it only applies to lunch and supper.")

        st.divider()
        st.subheader("Conditions")
        weather = st.radio("Weather", WEATHERS, horizontal=True,
                           format_func=lambda w: WEATHER_LABELS[w])
        temperature = st.slider("Temperature (°C)", 15.0, 40.0, 29.0, 0.5)
        students_present = st.number_input("Hostel students present", min_value=0, max_value=20000,
                                           value=1000 if semester_break else 11800, step=100,
                                           key=f"students_{mode}")

        st.divider()
        st.subheader(f"Recent demand for {meal.lower()}")
        typical = int(DEFAULT_DEMAND[meal] * (0.08 if semester_break else 1))
        c1, c2, c3 = st.columns(3)
        lag_1 = c1.number_input("Yesterday", min_value=0, value=typical, step=100,
                                key=f"lag1_{mode}_{meal}")
        lag_7 = c2.number_input("Same day last week", min_value=0, value=typical, step=100,
                                key=f"lag7_{mode}_{meal}")
        roll_7 = c3.number_input("Average of last 7 days", min_value=0, value=typical, step=100,
                                 key=f"roll7_{mode}_{meal}")

        st.divider()
        st.subheader("Kitchen's plan")
        use_plan = st.toggle("Compare with how many meals the kitchen plans to cook")
        planned = st.number_input("Meals the kitchen plans to cook", min_value=0, value=7000,
                                  step=100, disabled=not use_plan, key="planned")

    # ---------------- results ----------------
    with right:
        inputs = dict(day=day, meal=meal, weather=weather, temperature=temperature,
                      students_present=students_present, exam_week=exam_week,
                      public_holiday=public_holiday, semester_break=semester_break,
                      special_menu=special_menu, days_since_break=days_since_break,
                      lag_1=lag_1, lag_7=lag_7, roll_7=roll_7)
        errors, warnings = validate_inputs(**inputs)

        if errors:
            st.error("Fix these to see a prediction:")
            for message in errors:
                st.error(message)
        else:
            prediction = predict_demand(package, **inputs)
            st.markdown(ticket_html(prediction, meal, day, students_present), unsafe_allow_html=True)

            flags = flag_list(day=day, meal=meal, weather=weather, exam_week=exam_week,
                              public_holiday=public_holiday, semester_break=semester_break,
                              special_menu=special_menu, days_since_break=days_since_break)
            badges = "".join(f'<span class="flag flag-{kind}">{text}</span>' for text, kind in flags)
            st.markdown(f'<div class="flags">{badges}</div>', unsafe_allow_html=True)

            for message in warnings:
                st.warning(message)

            if use_plan:
                st.markdown(plan_html(compare_with_plan(prediction, planned)), unsafe_allow_html=True)

            with st.expander("What the model received"):
                row = build_row(package["features"], **inputs)
                st.dataframe(row.T.rename(columns={0: "value"}), use_container_width=True)

            name, mae = package.get("name", "The model"), package.get("test_MAE")
            if mae:
                st.caption(f"{name} was off by about {mae:,} meals on average on the 2025 test data.")


if __name__ == "__main__":
    main()