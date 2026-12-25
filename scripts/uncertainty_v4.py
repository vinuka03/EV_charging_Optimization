"""Replay paired Version 4 residuals with the existing Stage 6 DEAP experiment."""

import argparse
import shutil

import numpy as np
import pandas as pd

import optimize_charging as stage6
from baseline_greedy import greedy_schedule
from charging_simulation import SCHEDULER_COLUMNS, make_slots


V4 = stage6.DATA / "departure_prediction_v4"
OUTPUT = stage6.DATA / "uncertainty_v4"
SMOKE_DATE = "2020-01-21"
SOURCE = "residual_source_session_id"


def paired_scenarios(predictions, roster):
    residuals = pd.read_csv(V4 / "validation_residuals.csv", dtype={"session_id": str})
    validation = roster.loc[roster["split"] == "validation"]
    if (len(residuals) != 533 or residuals.session_id.duplicated().any()
            or not residuals.split.eq("validation").all()
            or set(zip(residuals.date, residuals.session_id)) != set(zip(validation.date, validation.session_id))):
        raise ValueError("Version 4 residuals differ from the validation cohort.")
    np.testing.assert_allclose(
        residuals.residual_min, residuals.actual_remaining_min - residuals.predicted_remaining_min,
        rtol=0, atol=1e-8,
    )
    pool = residuals.set_index("session_id").residual_min
    draws = pd.read_csv(stage6.DEFAULT_SCENARIOS, usecols=["date", "scenario_id", "session_id", SOURCE])
    if len(draws) != len(predictions) * 50 or draws.duplicated(["date", "scenario_id", "session_id"]).any():
        raise ValueError("Duplicate or missing original scenario draws.")
    scenarios = draws.join(predictions.drop(columns="split"), on="session_id", rsuffix="_prediction")
    if not scenarios.date.eq(scenarios.pop("date_prediction")).all():
        raise ValueError("Prediction and scenario dates disagree.")
    scenarios["sampled_residual_min"] = scenarios[SOURCE].map(pool)
    raw = scenarios.predicted_remaining_min + scenarios.sampled_residual_min
    if not np.isfinite(raw).all():
        raise ValueError("Unmapped validation draw or missing prediction.")
    scenarios["duration_clipped_to_zero"] = raw < 0
    scenarios["simulated_remaining_min"] = raw.clip(lower=0)
    scenarios["simulated_departure_time"] = (
        scenarios.planning_time + pd.to_timedelta(scenarios.simulated_remaining_min, unit="min")
    )
    path = OUTPUT / "departure_scenarios.csv"
    scenarios.to_csv(path, index=False)
    saved = stage6.load_scenarios(path)
    pd.testing.assert_frame_equal(saved[draws.columns], draws)
    np.testing.assert_allclose(saved.sampled_residual_min, pool.loc[draws[SOURCE]], rtol=0, atol=1e-9)
    np.testing.assert_allclose(saved.simulated_remaining_min, np.maximum(raw, 0), rtol=0, atol=1e-9)
    for date, batch in predictions.groupby("date"):
        stage6.scenario_matrix(saved, date, batch.index.tolist())
    print(f"Verified {len(saved)} draws, {saved[SOURCE].nunique()} sources, "
          f"{saved.duration_clipped_to_zero.sum()} clipped", flush=True)
    return saved


def fixed_controls(predictions):
    """Keep the stored traditional blocks and reconstruct V4 greedy once per date."""
    driver = stage6.read_driver_schedules(stage6.DEFAULT_SCHEDULES)
    metadata = pd.read_csv(stage6.DEFAULT_SCHEDULES, usecols=[
        "method", "date", "session_id", "station_id", "connection_time",
        "user_input_timestamp", "driver_stated_departure_time", "requested_energy_kwh",
    ], dtype={"station_id": str, "session_id": str})
    ml = metadata.loc[metadata.method == stage6.ML_METHOD].copy()
    ml["planning_departure_time"] = ml.session_id.map(predictions.predicted_departure_time)
    blocks = {}
    for date, batch in ml.groupby("date"):
        inputs = batch[SCHEDULER_COLUMNS].copy()
        inputs["driver_stated_departure_time"] = batch.planning_departure_time
        slots = make_slots(predictions.at[batch.session_id.iloc[0], "planning_time"])
        for block in greedy_schedule(inputs, slots):
            blocks[block.session_id] = block
    ml["scheduled_start"] = ml.session_id.map({sid: b.start for sid, b in blocks.items()})
    ml["scheduled_end"] = ml.session_id.map({sid: b.end for sid, b in blocks.items()})
    path = OUTPUT / "fixed_controls.csv"
    pd.concat([driver, ml], ignore_index=True).to_csv(path, index=False)
    return stage6.load_fixed_schedules(path, predictions), driver


def smoke_test():
    # These two planning-only inputs let Stage 6 verify its normal split and predictions.
    OUTPUT.mkdir(exist_ok=False)
    shutil.copyfile(stage6.DEFAULT_PREDICTION_DIR / "split_assignments.csv", OUTPUT / "split_assignments.csv")
    pd.read_csv(V4 / "predictions.csv", usecols=[
        "date", "session_id", "split", "planning_time", "predicted_remaining_min", "predicted_departure_time",
    ]).to_csv(OUTPUT / "predictions.csv", index=False)
    predictions = stage6.load_test_predictions(OUTPUT)
    roster = pd.read_csv(OUTPUT / "split_assignments.csv", dtype=str)
    scenarios = paired_scenarios(predictions, roster)
    ml, driver = fixed_controls(predictions)
    batch = ml.loc[ml.date == SMOKE_DATE].sort_values("session_id").reset_index(drop=True)
    matrix = stage6.scenario_matrix(scenarios, SMOKE_DATE, batch.session_id.tolist())
    _, front, history, selection = stage6.optimize_day(
        SMOKE_DATE, batch, driver.loc[driver.date == SMOKE_DATE],
        predictions.loc[predictions.date == SMOKE_DATE], matrix, True,
    )
    smoke = OUTPUT / "smoke"
    smoke.mkdir()
    pd.DataFrame(front).to_csv(smoke / "pareto_fronts.csv", index=False)
    pd.DataFrame(history).to_csv(smoke / "convergence_history.csv", index=False)
    pd.DataFrame([selection]).to_csv(smoke / "selection_details.csv", index=False)
    print(selection)


def verify_and_compare():
    result = OUTPUT / "nsga2"
    daily = pd.read_csv(result / "daily_results.csv")
    checks = pd.read_csv(result / "constraint_verification.csv")
    selection = pd.read_csv(result / "selection_details.csv")
    if (len(daily) != 37 * 4 or checks.evaluations.sum() != 37 * 4 * 51
            or checks.constraint_violations.sum() or not selection.baseline_fulfillment_requirement_met.all()):
        raise RuntimeError("Incomplete evaluation or failed constraint checks.")
    smoke = pd.read_csv(OUTPUT / "smoke/pareto_fronts.csv")
    fronts = pd.read_csv(result / "pareto_fronts.csv")
    pd.testing.assert_frame_equal(
        smoke, fronts.loc[fronts.date == SMOKE_DATE].reset_index(drop=True),
        check_dtype=False, atol=1e-8, rtol=0,
    )
    saved = pd.read_csv(V4 / "greedy_daily_results.csv")
    original_daily = pd.read_csv(stage6.DEFAULT_OUTPUT / "daily_results.csv")
    controls = {
        stage6.ML_METHOD: saved[saved.method == "version_4"],
        stage6.DRIVER_METHOD: original_daily[original_daily.method == stage6.DRIVER_METHOD],
    }
    for method, reference in controls.items():
        rows = daily[daily.method == method].set_index("date").sort_index()
        reference = reference.set_index("date").sort_index()
        pd.testing.assert_index_equal(rows.index, reference.index)
        for metric in ["electricity_cost_usd", "peak_power_kw", "undelivered_energy_kwh"]:
            column = metric if method == stage6.ML_METHOD else "recorded_" + metric
            np.testing.assert_allclose(rows["recorded_" + metric], reference[column], atol=1e-7, rtol=0)

    comparison = pd.read_csv(result / "comparison.csv")
    original = pd.read_csv(stage6.DEFAULT_OUTPUT / "comparison.csv")
    median = pd.read_csv(V4 / "greedy_comparison.csv").set_index("method").loc["driver_median"]
    recorded = comparison[comparison.evaluation == "recorded"].copy()
    recorded.loc[len(comparison)] = {
        **median.to_dict(), "method": "driver_median", "evaluation": "recorded",
        "fully_charged_vehicles": median.fully_charged_vehicle_count,
    }
    if recorded.isna().any().any() or median.constraint_violations:
        raise ValueError("Missing or invalid recorded benchmark.")
    recorded.to_csv(OUTPUT / "recorded_comparison.csv", index=False)
    comparison[comparison.evaluation == "expected"].to_csv(OUTPUT / "expected_comparison.csv", index=False)
    paired = pd.concat([
        table[(table.method == stage6.NSGA_METHOD) & (table.evaluation == "recorded")].assign(model=name)
        for table, name in [(original, "original_rf"), (recorded, "version_4")]
    ])
    paired.to_csv(OUTPUT / "recorded_deap_comparison.csv", index=False)
    print(recorded.to_string(index=False))
    print(selection.selection_source.value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Prepare paired draws and verify January 21 first")
    if parser.parse_args().smoke:
        smoke_test()
    else:
        if not (OUTPUT / "smoke/selection_details.csv").exists():
            raise RuntimeError("Run --smoke first.")
        result = OUTPUT / "nsga2"
        result.mkdir(exist_ok=False)
        stage6.run_evaluation(
            stage6.DEFAULT_INPUT, OUTPUT, OUTPUT / "fixed_controls.csv",
            OUTPUT / "departure_scenarios.csv", result, None,
        )
        verify_and_compare()
