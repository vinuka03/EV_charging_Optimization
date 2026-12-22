"""Stage 4: compare stated- and ML-predicted-departure greedy schedules."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baseline_greedy import greedy_schedule
from charging_simulation import (
    SCHEDULER_COLUMNS,
    TIMEZONE,
    daily_instances,
    load_sessions,
    make_slots,
    simulate_schedule,
)
from departure_prediction import build_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/processed/ACN_Data_Caltech_2019_2021_cleaned.csv"
DEFAULT_PREDICTION_DIR = PROJECT_ROOT / "data/processed/departure_prediction"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/ml_greedy"
DRIVER_METHOD = "driver_stated_greedy"
ML_METHOD = "ml_predicted_greedy"
EXPECTED_TEST_DATES = 37
EXPECTED_TEST_SESSIONS = 588


def load_test_predictions(prediction_dir):
    """Read the held-out roster and only the saved planning-time predictions."""
    assignments = pd.read_csv(prediction_dir / "split_assignments.csv", dtype=str)
    test = assignments.loc[assignments["split"] == "test"]
    if (
        len(test) != EXPECTED_TEST_SESSIONS
        or test["date"].nunique() != EXPECTED_TEST_DATES
        or test["session_id"].duplicated().any()
    ):
        raise ValueError("The saved test split does not match the verified test cohort.")

    predictions = pd.read_csv(
        prediction_dir / "predictions.csv",
        usecols=[
            "date", "session_id", "split", "planning_time",
            "predicted_remaining_min", "predicted_departure_time",
        ],
        dtype={"date": str, "session_id": str, "split": str},
    )
    predictions = predictions.loc[predictions["split"] == "test"].copy()
    if (
        len(predictions) != len(test)
        or set(zip(predictions["date"], predictions["session_id"]))
        != set(zip(test["date"], test["session_id"]))
    ):
        raise ValueError("The saved predictions do not match the test split.")

    for column in ["planning_time", "predicted_departure_time"]:
        predictions[column] = pd.to_datetime(
            predictions[column], format="mixed", utc=True
        ).dt.tz_convert(TIMEZONE)
    return predictions.set_index("session_id")


def verify_model_predictions(model, planning_time, eligible, predictions, user_ids):
    """Confirm the saved predictions using the existing fitted pipeline."""
    feature_inputs = eligible[
        ["session_id", "connection_time", "driver_stated_departure_time",
         "requested_energy_kwh"]
    ].assign(
        planning_time=planning_time,
        user_id=eligible["session_id"].map(user_ids),
    )
    if feature_inputs["user_id"].isna().any():
        raise ValueError("A test session is missing its user ID.")

    predicted = model.predict(build_features(feature_inputs))
    saved = predictions.loc[eligible["session_id"]]
    if not np.allclose(predicted, saved["predicted_remaining_min"], rtol=0, atol=1e-8):
        raise ValueError("The saved predictions differ from the trained model's output.")

    remaining = (
        saved["predicted_departure_time"] - planning_time
    ).dt.total_seconds() / 60
    if (
        not saved["planning_time"].eq(planning_time).all()
        or not np.allclose(remaining, predicted, rtol=0, atol=1e-7)
    ):
        raise ValueError("The saved predicted departure timestamps are inconsistent.")


def summarize_comparison(daily_results):
    comparison = []
    for method, days in daily_results.groupby("method", sort=False):
        requested = days["requested_energy_kwh"].sum()
        delivered = days["delivered_energy_kwh"].sum()
        comparison.append({
            "method": method,
            "scheduling_instances": len(days),
            "eligible_vehicle_count": days["eligible_vehicle_count"].sum(),
            "requested_energy_kwh": requested,
            "delivered_energy_kwh": delivered,
            "total_electricity_cost_usd": days["electricity_cost_usd"].sum(),
            "mean_daily_peak_power_kw": days["peak_power_kw"].mean(),
            "maximum_peak_power_kw": days["peak_power_kw"].max(),
            "total_undelivered_energy_kwh": days["undelivered_energy_kwh"].sum(),
            "energy_fulfillment_pct": 100 * delivered / requested,
            "fully_charged_vehicle_count": days["fully_charged_vehicle_count"].sum(),
            "unscheduled_vehicle_count": days["unscheduled_vehicle_count"].sum(),
            "constraint_violations": days["constraint_violations"].sum(),
        })
    return pd.DataFrame(comparison)


def run_comparison(input_path, prediction_dir, output_dir):
    sessions = load_sessions(input_path)
    user_ids = pd.read_csv(
        input_path, usecols=["session_id", "user_id"],
        dtype={"session_id": str, "user_id": str},
    ).set_index("session_id")["user_id"]
    predictions = load_test_predictions(prediction_dir)
    model = joblib.load(prediction_dir / "random_forest_model.joblib")

    test_dates = set(predictions["date"])
    processed_dates = set()
    daily_results = []
    schedules = []

    for planning_time, eligible in daily_instances(sessions):
        date = planning_time.date().isoformat()
        if date not in test_dates:
            continue

        saved = predictions.loc[predictions["date"] == date]
        if set(saved.index) != set(eligible["session_id"]):
            raise ValueError(f"Test eligibility differs from the saved roster on {date}.")
        verify_model_predictions(model, planning_time, eligible, saved, user_ids)
        slots = make_slots(planning_time)

        for method in [DRIVER_METHOD, ML_METHOD]:
            # Both methods use the same scheduler interface and algorithm.
            # Only the deadline column in this isolated planning frame changes.
            planning_vehicles = eligible[SCHEDULER_COLUMNS].copy()
            if method == ML_METHOD:
                planning_vehicles["driver_stated_departure_time"] = (
                    planning_vehicles["session_id"].map(saved["predicted_departure_time"])
                )
            deadlines = planning_vehicles.set_index("session_id")[
                "driver_stated_departure_time"
            ].to_dict()
            schedule = greedy_schedule(planning_vehicles, slots)

            # Preserve the original observations for evaluating actual outcomes.
            daily, vehicles, _ = simulate_schedule(
                eligible, slots, schedule, planning_deadlines=deadlines
            )
            daily_results.append({
                "method": method,
                **daily,
                "driver_stated_overdue_vehicle_count": daily["overdue_vehicle_count"],
                "overdue_vehicle_count": sum(
                    deadline <= planning_time for deadline in deadlines.values()
                ),
            })
            for vehicle in vehicles:
                session_id = vehicle["session_id"]
                deadline = deadlines[session_id]
                schedules.append({
                    "method": method,
                    **vehicle,
                    "predicted_departure_time": saved.at[session_id, "predicted_departure_time"],
                    "planning_departure_time": deadline,
                    "driver_stated_overdue_at_planning": vehicle["overdue_at_planning"],
                    "overdue_at_planning": deadline <= planning_time,
                })
        processed_dates.add(date)

    if processed_dates != test_dates:
        raise ValueError("Some saved test dates were not reconstructed.")

    daily_results = pd.DataFrame(daily_results)
    schedules = pd.DataFrame(schedules)
    comparison = summarize_comparison(daily_results)

    output_dir.mkdir(parents=True, exist_ok=True)
    daily_results.to_csv(output_dir / "daily_results.csv", index=False, float_format="%.9f")
    schedules.to_csv(
        output_dir / "charging_schedules.csv", index=False, float_format="%.9f"
    )
    comparison.to_csv(output_dir / "comparison.csv", index=False, float_format="%.9f")

    print(
        f"Verified the saved model's predictions for {len(predictions)} sessions "
        f"across {len(test_dates)} held-out dates."
    )
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved comparison artifacts to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_comparison(args.input, args.prediction_dir, args.output_dir)


if __name__ == "__main__":
    main()
