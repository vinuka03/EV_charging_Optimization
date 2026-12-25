"""Read the planning inputs and verify the saved coursework comparisons."""

from dataclasses import dataclass

import pandas as pd

from departure_scenarios import load_fixed_schedules, load_scenarios
from ml_greedy import load_test_predictions
from optimize_charging import (
    DATA,
    METHOD_LABELS,
    DEFAULT_OUTPUT as SAVED_RESULTS,
    DEFAULT_PREDICTION_DIR,
    DEFAULT_SCENARIOS,
    DEFAULT_SCHEDULES,
    read_driver_schedules,
)


@dataclass(frozen=True)
class DemoData:
    vehicle_counts: dict[str, int]
    comparison: pd.DataFrame
    daily: pd.DataFrame
    predictions: pd.DataFrame
    ml_schedules: pd.DataFrame
    driver_schedules: pd.DataFrame
    scenarios: pd.DataFrame


def load_demo_data():
    predictions = load_test_predictions(DEFAULT_PREDICTION_DIR)
    vehicle_counts = predictions.groupby("date", sort=True).size().to_dict()
    ml = load_fixed_schedules(DEFAULT_SCHEDULES, predictions)
    driver = read_driver_schedules(DEFAULT_SCHEDULES)
    scenarios = load_scenarios(DEFAULT_SCENARIOS)
    if (
        len(driver) != len(predictions)
        or set(zip(driver["date"], driver["session_id"]))
        != set(zip(predictions["date"], predictions.index))
        or set(scenarios["date"]) != set(vehicle_counts)
    ):
        raise ValueError("The saved greedy schedules or scenarios differ from the test cohort.")

    daily = pd.read_csv(SAVED_RESULTS / "daily_results.csv")
    expected_pairs = {(method, date) for method in METHOD_LABELS for date in vehicle_counts}
    if (
        len(daily) != len(expected_pairs)
        or set(zip(daily["method"], daily["date"])) != expected_pairs
        or not daily["eligible_vehicle_count"].eq(daily["date"].map(vehicle_counts)).all()
    ):
        raise ValueError("The saved daily results differ from the test cohort.")

    # Stage 7 supplies the display tables. Confirm they match the Stage 6 totals.
    labels_to_methods = {label: method for method, label in METHOD_LABELS.items()}
    comparison = pd.concat([
        pd.read_csv(DATA / "results_analysis" / f"{evaluation}_comparison.csv")
        .assign(evaluation=evaluation)
        for evaluation in ["expected", "recorded"]
    ], ignore_index=True)
    comparison["method"] = comparison["method"].map(labels_to_methods)
    verified = pd.read_csv(SAVED_RESULTS / "comparison.csv")
    keys = ["method", "evaluation"]
    pd.testing.assert_frame_equal(
        comparison[verified.columns].sort_values(keys).reset_index(drop=True),
        verified.sort_values(keys).reset_index(drop=True),
        check_dtype=False, rtol=0, atol=1e-7,
    )
    return DemoData(vehicle_counts, comparison, daily, predictions, ml, driver, scenarios)
