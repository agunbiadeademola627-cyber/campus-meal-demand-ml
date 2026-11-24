"""
Synthetic campus cafeteria dataset generator (Campus Meal Demand ML, Group 1).

Meals are covered by tuition, so "demand" = how many hostel students want a meal.
The kitchen has to guess how much to cook, which creates waste (cooked too much)
or shortages (students turned away because the food ran out).

TARGET to predict: meals_demanded  (= meals_served + students_turned_away)
Do NOT use as features: meals_served, students_turned_away, food_wasted, meals_prepared

Run from the repo root:
    python data/generate_campus_data.py            # messy data (for cleaning practice)
    python data/generate_campus_data.py --clean    # no missing values / duplicates

Output: data/raw/campus_meals.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

SEED = 42
START, END = "2023-01-01", "2025-12-31"

# ---- Settings you can tweak ------------------------------------------------
POP_MIN, POP_MAX = 11000, 12500          # hostel students physically on campus that day (off-campus students excluded; drops during breaks) during term
RAIN_MONTHS = {4, 5, 6, 7, 8, 9, 10}     # change if your rainy season differs
# Meal plans: L/S (lunch + supper) or B/L/S (breakfast + lunch + supper).
# Only B/L/S students can eat breakfast, so breakfast demand is capped by their share.
BLS_SHARE = 0.40            # ASSUMPTION: 40% of students are on B/L/S. Change to your real split.
BREAKFAST_SHOW_UP = 0.60    # of B/L/S students, how many actually come to breakfast (7-10am)
# Hostel students drift in and out during the day (classes, town, weekend outings),
# so the number present is a little different at each meal.
MEAL_PRESENCE = {"Breakfast": 1.00, "Lunch": 0.97, "Supper": 0.95}
WEEKEND_OUT = 0.97          # extra drop at lunch/supper on Sat & Sun (students out for the weekend)
# Serving windows: Breakfast 7-10am, Lunch 12-3pm, Supper 5-8pm
MEAL_RATE = {                # share of ALL students on campus who eat that meal
    "Breakfast": BLS_SHARE * BREAKFAST_SHOW_UP,   # = 0.24
    "Lunch": 0.62,
    "Supper": 0.55,
}
DAY_FACTOR = {0: 1.00, 1: 1.00, 2: 1.00, 3: 1.00, 4: 0.97, 5: 0.85, 6: 0.80}  # Mon=0
PUBLIC_HOLIDAYS = {(1, 1), (5, 1), (6, 12), (10, 1), (12, 25), (12, 26)}
BREAKS = [((12, 15), (1, 8)), ((7, 20), (9, 10))]   # (start month/day, end month/day)
EXAM_WINDOWS = [((12, 1), (12, 14)), ((7, 6), (7, 19)),
                ((10, 20), (10, 26)), ((3, 10), (3, 16))]
# -----------------------------------------------------------------------------


def in_range(md, start, end):
    """Is (month, day) inside [start, end]? Handles ranges that wrap the new year."""
    if start <= end:
        return start <= md <= end
    return md >= start or md <= end


def generate(rng):
    year_base = {y: rng.integers(11300, 12200) for y in range(2023, 2026)}
    history = {m: [] for m in MEAL_RATE}   # past served counts per meal (kitchen's memory)
    days_since_break = 100
    rows = []

    for d in pd.date_range(START, END):
        md = (d.month, d.day)
        on_break = any(in_range(md, s, e) for s, e in BREAKS)
        exam = any(in_range(md, s, e) for s, e in EXAM_WINDOWS) and not on_break
        holiday = md in PUBLIC_HOLIDAYS
        days_since_break = 0 if on_break else days_since_break + 1

        # hostel students physically on campus that day (off-campus students excluded; drops during breaks)
        if on_break:
            pop = int(rng.integers(600, 1500))
        else:
            pop = int(np.clip(year_base[d.year] * rng.normal(1, 0.01), POP_MIN, POP_MAX))
            if days_since_break <= 7:          # students still trickling back
                pop = int(pop * 0.88)

        # weather: the day has an overall mood, and each meal gets its own conditions
        rain_p = 0.45 if d.month in RAIN_MONTHS else 0.08
        r = rng.random()
        day_weather = "Rainy" if r < rain_p else ("Cloudy" if r < rain_p + 0.25 else "Clear")
        doy = d.dayofyear
        day_temp = 29 + 2 * np.sin(2 * np.pi * (doy - 60) / 365) + rng.normal(0, 1.2)

        for meal, rate in MEAL_RATE.items():
            special = int(meal != "Breakfast" and rng.random() < 0.15)

            # hostel students actually around at THIS meal
            meal_pop = pop * MEAL_PRESENCE[meal] * rng.normal(1, 0.005)
            if d.dayofweek >= 5 and meal != "Breakfast":
                meal_pop *= WEEKEND_OUT
            meal_pop = int(meal_pop)

            # weather at this meal (it can rain at lunch and clear up by supper)
            stay = rng.random()
            if day_weather == "Rainy":
                weather = "Rainy" if stay < 0.65 else "Cloudy"
            elif day_weather == "Cloudy":
                weather = "Cloudy" if stay < 0.80 else "Clear"
            else:
                weather = "Clear" if stay < 0.90 else "Cloudy"
            # cooler in the morning and evening, warmest at lunch; rain cools things down
            temp = day_temp + {"Breakfast": -2.0, "Lunch": 2.0, "Supper": -1.0}[meal] \
                - (2.5 if weather == "Rainy" else 0) + rng.normal(0, 0.5)

            demand = meal_pop * rate * DAY_FACTOR[d.dayofweek]
            if exam:
                demand *= 0.92 if meal == "Breakfast" else 1.10
            if weather == "Rainy":
                demand *= 0.90 if meal == "Breakfast" else 0.94
            if special:
                demand *= 1.12
            if holiday:
                demand *= 0.60
            if temp > 32:
                demand *= 0.97
            demand *= rng.normal(1, 0.03)
            demanded = int(min(max(round(demand), 0), meal_pop))   # students who WANT a meal

            # kitchen guesses from the last 7 days of demand for this meal, plus a 10% safety margin
            past = history[meal][-7:]
            guess = (np.mean(past) if past else meal_pop * rate) * 1.10
            prepared = int(guess * rng.normal(1, 0.03))
            history[meal].append(demanded)

            # you can't serve food that wasn't cooked
            served = min(demanded, prepared)
            turned_away = demanded - served          # came for a meal, food had run out

            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "day_of_week": d.day_name(),
                "meal_type": meal,
                "hostel_students_present": meal_pop,
                "weather": weather,
                "temperature_c": round(temp, 1),
                "exam_week": int(exam),
                "public_holiday": int(holiday),
                "semester_break": int(on_break),
                "special_menu": special,
                "meals_prepared": prepared,
                "meals_served": served,
                "students_turned_away": turned_away,
                "food_wasted": prepared - served,
                "meals_demanded": demanded,          # TARGET = served + turned away
            })

    return pd.DataFrame(rows)


def add_mess(df, rng):
    """Sprinkle realistic data problems for the cleaning step."""
    n = len(df)
    df.loc[rng.choice(n, int(n * 0.015), replace=False), "weather"] = np.nan
    df.loc[rng.choice(n, int(n * 0.010), replace=False), "temperature_c"] = np.nan
    low = rng.choice(n, int(n * 0.03), replace=False)
    df.loc[low, "weather"] = df.loc[low, "weather"].str.lower()      # 'rainy' vs 'Rainy'
    typo = rng.choice(n, 6, replace=False)
    df.loc[typo, "meals_demanded"] = df.loc[typo, "meals_demanded"] * 10   # extra-zero typos
    dupes = df.sample(int(n * 0.005), random_state=SEED)
    return pd.concat([df, dupes]).sort_values("date", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true", help="skip the injected data problems")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    data = generate(rng)
    if not args.clean:
        data = add_mess(data, rng)

    os.makedirs("data/raw", exist_ok=True)
    data.to_csv("data/raw/campus_meals.csv", index=False)
    print(f"Saved {len(data)} rows to data/raw/campus_meals.csv")