"""Stage 5: bootstrap departure residuals and evaluate fixed ML-greedy schedules."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from charging_simulation import (
    TIMEZONE,
    ChargingInterval,
    make_slots,
    simulate_schedule,
)
from ml_greedy import ML_METHOD, load_test_predictions, verify_model_predictions


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/processed/ACN_Data_Caltech_2019_2021_cleaned.csv"
DEFAULT_PREDICTION_DIR = PROJECT_ROOT / "data/processed/departure_prediction"
DEFAULT_SCHEDULES = PROJECT_ROOT / "data/processed/ml_greedy/charging_schedules.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/departure_scenarios"
SCENARIO_COUNT = 50
RANDOM_SEED = 42
VALIDATION_RESIDUAL_COUNT = 533
SCENARIO_TIME_COLUMNS = [
    "planning_time", "predicted_departure_time", "simulated_departure_time"
]


def load_validation_residuals(prediction_dir):
    residuals = pd.read_csv(
        prediction_dir / "validation_residuals.csv",
        usecols=["date", "session_id", "split", "residual_min"],
        dtype={"date": str, "session_id": str, "split": str},
    )
    assignments = pd.read_csv(prediction_dir / "split_assignments.csv", dtype=str)
    validation = assignments.loc[assignments["split"] == "validation"]
    if (
        len(residuals) != VALIDATION_RESIDUAL_COUNT
        or not residuals["split"].eq("validation").all()
        or len(residuals) != len(validation)
        or set(zip(residuals["date"], residuals["session_id"]))
        != set(zip(validation["date"], validation["session_id"]))
        or not np.isfinite(residuals["residual_min"]).all()
    ):
        raise ValueError("The residual pool must match the 533 validation sessions.")
    return residuals.sort_values(["date", "session_id"]).reset_index(drop=True)


def generate_scenarios(predictions, residuals):
    """Draw independent residuals per vehicle and scenario from the validation pool."""
    rng = np.random.default_rng(RANDOM_SEED)
    scenario_days = []
    ordered = predictions.reset_index().sort_values(["date", "session_id"])

    for _, day in ordered.groupby("date", sort=True):
        day = day[[
            "date", "session_id", "planning_time",
            "predicted_remaining_min", "predicted_departure_time",
        ]]
        # Rows are ordered by date, scenario number, and session ID.
        draws = rng.choice(
            len(residuals), size=(SCENARIO_COUNT, len(day)), replace=True
        ).ravel()
        sampled = residuals.iloc[draws]
        scenarios = pd.concat([day] * SCENARIO_COUNT, ignore_index=True)
        scenarios.insert(1, "scenario_id", np.repeat(
            np.arange(1, SCENARIO_COUNT + 1), len(day)
        ))
        scenarios["residual_source_session_id"] = sampled["session_id"].to_numpy()
        scenarios["sampled_residual_min"] = sampled["residual_min"].to_numpy()
        raw_duration = (
            scenarios["predicted_remaining_min"] + scenarios["sampled_residual_min"]
        )
        scenarios["duration_clipped_to_zero"] = raw_duration.lt(0)
        scenarios["simulated_remaining_min"] = raw_duration.clip(lower=0)
        scenarios["simulated_departure_time"] = (
            scenarios["planning_time"]
            + pd.to_timedelta(scenarios["simulated_remaining_min"], unit="min")
        )
        scenario_days.append(scenarios)

    return pd.concat(scenario_days, ignore_index=True)


def load_scenarios(path):
    """Load the persisted common scenarios for any scheduling method."""
    scenarios = pd.read_csv(
        path,
        dtype={"date": str, "session_id": str, "residual_source_session_id": str},
    )
    for column in SCENARIO_TIME_COLUMNS:
        scenarios[column] = pd.to_datetime(
            scenarios[column], format="mixed", utc=True
        ).dt.tz_convert(TIMEZONE)
    return scenarios


def load_fixed_schedules(schedule_path, predictions):
    """Load Stage 4's ML allocations and known observations, excluding actual outcomes."""
    schedules = pd.read_csv(
        schedule_path,
        usecols=[
            "method", "date", "session_id", "station_id", "connection_time",
            "user_input_timestamp", "driver_stated_departure_time",
            "requested_energy_kwh", "scheduled_start", "scheduled_end",
            "planning_departure_time",
        ],
        dtype={"date": str, "session_id": str, "station_id": str, "method": str},
    )
    schedules = schedules.loc[schedules["method"] == ML_METHOD].copy()
    if (
        len(schedules) != len(predictions)
        or set(zip(schedules["date"], schedules["session_id"]))
        != set(zip(predictions["date"], predictions.index))
    ):
        raise ValueError("The fixed ML schedules do not match the test prediction roster.")

    for column in [
        "connection_time", "user_input_timestamp", "driver_stated_departure_time",
        "scheduled_start", "scheduled_end", "planning_departure_time",
    ]:
        schedules[column] = pd.to_datetime(
            schedules[column], format="mixed", utc=True
        ).dt.tz_convert(TIMEZONE)
    if not schedules["scheduled_start"].isna().eq(schedules["scheduled_end"].isna()).all():
        raise ValueError("A fixed charging interval is missing a start or end.")
    if not schedules["planning_departure_time"].eq(
        schedules["session_id"].map(predictions["predicted_departure_time"])
    ).all():
        raise ValueError("The fixed ML schedule uses different departure predictions.")
    return schedules


def prepare_batches(schedules, predictions, model, user_ids):
    batches = []
    for date, eligible in schedules.groupby("date", sort=True):
        saved = predictions.loc[predictions["date"] == date]
        planning_time = saved["planning_time"].iloc[0]
        verify_model_predictions(model, planning_time, eligible, saved, user_ids)
        slots = make_slots(planning_time)
        blocks = [
            ChargingInterval(row.session_id, row.scheduled_start, row.scheduled_end)
            for row in eligible.itertuples(index=False)
            if pd.notna(row.scheduled_start)
        ]
        deadlines = eligible.set_index("session_id")["planning_departure_time"].to_dict()
        batches.append((date, eligible, slots, blocks, deadlines))
    return batches


def evaluate_scenarios(batches, scenarios):
    """Replay the same fixed intervals under each persisted departure scenario."""
    if set(scenarios["date"]) != {date for date, _, _, _, _ in batches}:
        raise ValueError("The scenario dates do not match the fixed scheduling instances.")
    results = []
    example = None

    for date, eligible, slots, blocks, deadlines in batches:
        day = scenarios.loc[scenarios["date"] == date]
        if set(day["scenario_id"]) != set(range(1, SCENARIO_COUNT + 1)):
            raise ValueError(f"Incorrect scenario count on {date}.")
        for scenario_id, departures in day.groupby("scenario_id", sort=True):
            if (
                len(departures) != len(eligible)
                or set(departures["session_id"]) != set(eligible["session_id"])
            ):
                raise ValueError(f"Incomplete or duplicate scenario roster on {date}.")
            simulated = departures.set_index("session_id")["simulated_departure_time"]
            # Even a zero-duration draw stays in the original batch.
            observations = eligible.assign(
                actual_departure_time=eligible["session_id"].map(simulated)
            )
            daily, vehicles, _ = simulate_schedule(
                observations, slots, blocks, planning_deadlines=deadlines
            )
            results.append({"scenario_id": scenario_id, **daily})

            # Keep a deterministic detailed example: first date, first scenario.
            if example is None:
                outcomes = pd.DataFrame(vehicles)[[
                    "session_id", "requested_energy_kwh", "scheduled_start",
                    "scheduled_end", "planned_energy_kwh", "actual_charging_start",
                    "actual_charging_end", "delivered_energy_kwh",
                    "undelivered_energy_kwh", "electricity_cost_usd", "fully_charged",
                ]].rename(columns={
                    "actual_charging_start": "simulated_charging_start",
                    "actual_charging_end": "simulated_charging_end",
                })
                example = departures.merge(outcomes, on="session_id", validate="one_to_one")
                example["planned_energy_lost_kwh"] = (
                    example["planned_energy_kwh"] - example["delivered_energy_kwh"]
                ).clip(lower=0)

    return pd.DataFrame(results), example


def evaluate_recorded_departures(batches, input_path):
    """Load actual test departure outcomes only for the final recorded evaluation."""
    recorded = pd.read_csv(
        input_path, usecols=["session_id", "actual_departure_time"],
        dtype={"session_id": str},
    ).set_index("session_id")["actual_departure_time"]
    recorded = pd.to_datetime(recorded, utc=True).dt.tz_convert(TIMEZONE)
    results = []
    for _, eligible, slots, blocks, deadlines in batches:
        observations = eligible.assign(
            actual_departure_time=eligible["session_id"].map(recorded)
        )
        if observations["actual_departure_time"].isna().any():
            raise ValueError("A final test evaluation is missing its recorded departure.")
        daily, _, _ = simulate_schedule(
            observations, slots, blocks, planning_deadlines=deadlines
        )
        results.append(daily)
    return pd.DataFrame(results)


def summarize_results(results, evaluation, repetitions):
    requested = results["requested_energy_kwh"].sum() / repetitions
    delivered = results["delivered_energy_kwh"].sum() / repetitions
    return {
        "evaluation": evaluation,
        "scheduling_instances": results["date"].nunique(),
        "scenarios_per_date": repetitions,
        "daily_evaluations": len(results),
        "vehicle_count": results["eligible_vehicle_count"].sum() // repetitions,
        "requested_energy_kwh": requested,
        "delivered_energy_kwh": delivered,
        "total_electricity_cost_usd": results["electricity_cost_usd"].sum() / repetitions,
        "mean_daily_peak_power_kw": results["peak_power_kw"].mean(),
        "maximum_peak_power_kw": results["peak_power_kw"].max(),
        "total_undelivered_energy_kwh": results["undelivered_energy_kwh"].sum() / repetitions,
        "energy_fulfillment_pct": 100 * delivered / requested,
        "fully_charged_vehicle_count": results["fully_charged_vehicle_count"].sum() / repetitions,
        "constraint_violations": results["constraint_violations"].sum(),
    }


def daily_expectations(scenario_results, recorded_results):
    expected = scenario_results.groupby("date", sort=True).agg(
        scenario_count=("scenario_id", "count"),
        eligible_vehicle_count=("eligible_vehicle_count", "first"),
        requested_energy_kwh=("requested_energy_kwh", "first"),
        expected_electricity_cost_usd=("electricity_cost_usd", "mean"),
        expected_peak_power_kw=("peak_power_kw", "mean"),
        maximum_scenario_peak_power_kw=("peak_power_kw", "max"),
        expected_undelivered_energy_kwh=("undelivered_energy_kwh", "mean"),
        expected_delivered_energy_kwh=("delivered_energy_kwh", "mean"),
        expected_fully_charged_vehicle_count=("fully_charged_vehicle_count", "mean"),
        scenario_constraint_violations=("constraint_violations", "sum"),
    ).reset_index()
    recorded = recorded_results[[
        "date", "electricity_cost_usd", "peak_power_kw", "undelivered_energy_kwh",
        "delivered_energy_kwh", "fully_charged_vehicle_count", "constraint_violations",
    ]].rename(columns=lambda column: column if column == "date" else f"recorded_{column}")
    return expected.merge(recorded, on="date", validate="one_to_one")


def run_simulation(input_path, prediction_dir, schedule_path, output_dir):
    predictions = load_test_predictions(prediction_dir)
    residuals = load_validation_residuals(prediction_dir)
    schedules = load_fixed_schedules(schedule_path, predictions)
    user_ids = pd.read_csv(
        input_path, usecols=["session_id", "user_id"],
        dtype={"session_id": str, "user_id": str},
    ).set_index("session_id")["user_id"]
    model = joblib.load(prediction_dir / "random_forest_model.joblib")
    batches = prepare_batches(schedules, predictions, model, user_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = output_dir / "departure_scenarios.csv"
    generate_scenarios(predictions, residuals).to_csv(
        scenario_path, index=False, float_format="%.10f"
    )
    # Evaluate the serialized file itself so later algorithms can use identical draws.
    scenarios = load_scenarios(scenario_path)
    scenario_results, example = evaluate_scenarios(batches, scenarios)
    recorded_results = evaluate_recorded_departures(batches, input_path)
    expected_daily = daily_expectations(scenario_results, recorded_results)
    summary = pd.DataFrame([
        summarize_results(scenario_results, "expected_scenarios", SCENARIO_COUNT),
        summarize_results(recorded_results, "recorded_departures", 1),
    ])

    scenario_results.to_csv(
        output_dir / "scenario_daily_results.csv", index=False, float_format="%.10f"
    )
    expected_daily.to_csv(
        output_dir / "expected_daily_results.csv", index=False, float_format="%.10f"
    )
    summary.to_csv(output_dir / "summary.csv", index=False, float_format="%.10f")
    example.to_csv(output_dir / "example_scenario.csv", index=False, float_format="%.10f")

    print(f"Scenario seed: {RANDOM_SEED}; validation residual pool: {len(residuals)}")
    print(f"Generated {len(scenarios):,} vehicle scenarios across "
          f"{len(scenario_results):,} daily evaluations.")
    print(f"Durations clipped to zero: {scenarios['duration_clipped_to_zero'].sum():,}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Detailed example: {example['date'].iloc[0]}, scenario {example['scenario_id'].iloc[0]}")
    print(f"Saved scenarios and results to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    parser.add_argument("--schedules", type=Path, default=DEFAULT_SCHEDULES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_simulation(args.input, args.prediction_dir, args.schedules, args.output_dir)


if __name__ == "__main__":
    main()
