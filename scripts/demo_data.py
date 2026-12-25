"""Read the planning inputs and verify the saved coursework comparisons."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import departure_prediction as original
import departure_prediction_v4 as v4
from departure_scenarios import load_fixed_schedules, load_scenarios
from ml_greedy import load_test_predictions
from optimize_charging import (
    DATA,
    DEFAULT_INPUT,
    DRIVER_METHOD,
    ML_METHOD,
    METHOD_LABELS,
    NSGA_METHOD,
    DEFAULT_OUTPUT,
    DEFAULT_PREDICTION_DIR,
    DEFAULT_SCENARIOS,
    DEFAULT_SCHEDULES,
    read_driver_schedules,
    summarize_comparison,
)


@dataclass(frozen=True)
class Experiment:
    label: str
    model_dir: Path
    prediction_dir: Path
    schedules: Path
    scenarios: Path
    results: Path
    analysis: Path


V4 = DATA / "uncertainty_v4"
EXPERIMENTS = {
    "v4": Experiment("Version 4", DATA / "departure_prediction_v4", V4,
                     V4 / "fixed_controls.csv", V4 / "departure_scenarios.csv",
                     V4 / "nsga2", V4 / "results_analysis"),
    "original": Experiment("Original", DEFAULT_PREDICTION_DIR, DEFAULT_PREDICTION_DIR,
                           DEFAULT_SCHEDULES, DEFAULT_SCENARIOS, DEFAULT_OUTPUT,
                           DATA / "results_analysis"),
}


@dataclass(frozen=True)
class DemoData:
    experiment: Experiment
    performance: pd.DataFrame
    selections: pd.DataFrame
    vehicle_counts: dict[str, int]
    comparison: pd.DataFrame
    daily: pd.DataFrame
    predictions: pd.DataFrame
    ml_schedules: pd.DataFrame
    driver_schedules: pd.DataFrame
    scenarios: pd.DataFrame


def prediction_performance(experiment, saved):
    """Read the matching test evaluation and check it against individual predictions."""
    scores = pd.read_csv(experiment.model_dir / "evaluation_results.csv")
    scores = scores.loc[scores["split"] == "test"].set_index("method")
    is_v4 = experiment == EXPERIMENTS["v4"]
    methods = {
        "version_4" if is_v4 else "random_forest": "predicted_remaining_min",
        "driver_stated": "driver_stated_remaining_min",
    }
    if is_v4:
        methods["driver_median"] = "median_min"
    scores = scores.loc[list(methods)].copy()
    counts = scores["sessions" if is_v4 else "session_count"]
    if len(saved) != 588 or len(scores) != len(methods) or not counts.eq(len(saved)).all():
        raise ValueError("The prediction evaluation must cover 588 test sessions.")
    for method, column in methods.items():
        error = (saved[column] - saved[original.TARGET]).abs()
        within = 100 * error.le(60).mean()
        if not is_v4:
            # The original evaluation lacks a 60-minute field. Recover the window from its saved rows.
            scores.loc[method, "within_60_pct"] = within
        np.testing.assert_allclose(
            scores.loc[method, ["mae_min", "within_60_pct"]].to_numpy(float),
            [error.mean(), within], rtol=0, atol=1e-7, err_msg=f"Incorrect {method} evaluation",
        )
    return scores[["mae_min", "within_60_pct"]]


def verify_forecasts(experiment, predictions, ml):
    """Replay inference on the entire cohort with the fitted planning-time pipeline."""
    folder = experiment.model_dir
    saved = pd.read_csv(folder / "predictions.csv").query("split == 'test'").set_index("session_id")
    pd.testing.assert_index_equal(saved.index.sort_values(), predictions.index.sort_values())
    saved = saved.loc[predictions.index]
    batch = ml.set_index("session_id").loc[predictions.index].copy()
    batch["planning_time"] = predictions["planning_time"]
    users = pd.read_csv(DEFAULT_INPUT, usecols=["session_id", "user_id"], dtype=str)
    batch["user_id"] = users.set_index("session_id")["user_id"].loc[batch.index]
    model = joblib.load(folder / "random_forest_model.joblib")
    if experiment == EXPERIMENTS["v4"]:
        history = pd.read_csv(folder / "driver_history.csv", dtype={"user_id": str}, index_col="user_id")
        fallback = pd.read_csv(folder / "fallback.csv").iloc[0].to_dict()
        inputs = v4.features(batch, (history, fallback))
        np.testing.assert_allclose(inputs[v4.HISTORY], saved[v4.HISTORY], rtol=0, atol=1e-8)
    else:
        inputs = original.build_features(batch)
    predicted = model.predict(inputs)
    for frame in (predictions, saved):
        np.testing.assert_allclose(predicted, frame["predicted_remaining_min"], rtol=0, atol=1e-8)
    timestamp_minutes = (
        predictions["predicted_departure_time"] - predictions["planning_time"]
    ).dt.total_seconds() / 60
    np.testing.assert_allclose(predicted, timestamp_minutes, rtol=0, atol=1e-7)
    return prediction_performance(experiment, saved)


def verify_scenarios(experiment, predictions, scenarios):
    residuals = pd.read_csv(experiment.model_dir / "validation_residuals.csv").set_index("session_id")
    sampled = scenarios["residual_source_session_id"].map(residuals["residual_min"])
    estimates = scenarios["session_id"].map(predictions["predicted_remaining_min"])
    if not scenarios["planning_time"].eq(scenarios["session_id"].map(predictions["planning_time"])).all():
        raise ValueError("Scenario and prediction planning times differ.")
    if (len(residuals) != 533 or len(scenarios) != 50 * len(predictions) or sampled.isna().any()
            or scenarios.duplicated(["session_id", "scenario_id"]).any()
            or not scenarios["date"].eq(scenarios["session_id"].map(predictions["date"])).all()
            or set(scenarios["scenario_id"]) != set(range(1, 51))):
        raise ValueError("Scenario draws differ from the selected test cohort or validation pool.")
    np.testing.assert_allclose(scenarios["predicted_remaining_min"], estimates, atol=1e-8, rtol=0)
    np.testing.assert_allclose(scenarios["sampled_residual_min"], sampled, atol=1e-8, rtol=0)
    durations = (scenarios["simulated_departure_time"] - scenarios["planning_time"]).dt.total_seconds() / 60
    np.testing.assert_allclose(durations, (estimates + sampled).clip(lower=0), atol=1e-7, rtol=0)


def verify_controls(results, driver, ml):
    """Check the two fixed inputs against the blocks used in the saved evaluation."""
    fields = ["scheduled_start", "scheduled_end"]
    saved = pd.read_csv(results / "charging_schedules.csv", usecols=["method", "session_id", *fields])
    for method, plan in [(DRIVER_METHOD, driver), (ML_METHOD, ml)]:
        actual = saved.loc[saved.method == method].set_index("session_id").sort_index()
        planned = plan.set_index("session_id").sort_index()
        pd.testing.assert_index_equal(actual.index, planned.index)
        for field in fields:
            times = pd.to_datetime(actual[field], format="mixed", utc=True)
            pd.testing.assert_series_equal(times, pd.to_datetime(planned[field], utc=True), check_freq=False)


def verify_selections(results, daily):
    selections = pd.read_csv(results / "selection_details.csv").set_index("date").sort_index()
    front = pd.read_csv(results / "pareto_fronts.csv")
    chosen = front.loc[front["selected"]].set_index("date").sort_index()
    ga = daily.loc[daily.method == NSGA_METHOD].set_index("date").sort_index()
    baseline = daily.loc[daily.method == ML_METHOD].set_index("date").sort_index()
    pd.testing.assert_index_equal(selections.index, ga.index)
    pd.testing.assert_index_equal(chosen.index, ga.index)
    np.testing.assert_array_equal(chosen.pareto_id, selections.selected_pareto_id)
    np.testing.assert_array_equal(front.groupby("date").size(), selections.pareto_solution_count)
    np.testing.assert_allclose(selections.baseline_expected_undelivered_kwh,
                               baseline.expected_undelivered_energy_kwh, atol=1e-7, rtol=0)
    for column in ["expected_electricity_cost_usd", "expected_peak_power_kw",
                   "expected_undelivered_energy_kwh"]:
        np.testing.assert_allclose(chosen[column], ga[column], atol=1e-7, rtol=0)
    return selections.join(chosen["chromosome"])


def verify_comparison(experiment, comparison, daily):
    """Check Section 7 against daily totals and the matching standalone exports."""
    keys = ["evaluation", "method"]
    verified = comparison.set_index(keys).sort_index()
    totals = summarize_comparison(daily).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(verified, totals, check_dtype=False, rtol=0, atol=1e-7)

    labels = {label: key for key, label in METHOD_LABELS.items()}
    for evaluation in ("expected", "recorded"):
        filename = f"{evaluation}_comparison.csv"
        if experiment == EXPERIMENTS["v4"]:
            frame = pd.read_csv(experiment.prediction_dir / filename)
            # The median benchmark has no scenario or daily DEAP rows.
            frame = frame.loc[frame.method.isin(METHOD_LABELS) & frame.evaluation.eq(evaluation)]
        else:
            frame = pd.read_csv(experiment.analysis / filename)
            frame["method"] = frame.method.map(labels)
        displayed = verified.loc[evaluation]
        exported = frame.set_index("method").sort_index()
        pd.testing.assert_frame_equal(
            displayed, exported[displayed.columns], check_dtype=False, rtol=0, atol=1e-7,
        )


def load_demo_data(version="v4"):
    experiment = EXPERIMENTS[version]
    predictions = load_test_predictions(experiment.prediction_dir)
    vehicle_counts = predictions.groupby("date", sort=True).size().to_dict()
    ml = load_fixed_schedules(experiment.schedules, predictions)
    driver = read_driver_schedules(experiment.schedules)
    scenarios = load_scenarios(experiment.scenarios)
    performance = verify_forecasts(experiment, predictions, ml)
    verify_scenarios(experiment, predictions, scenarios)
    if (
        len(driver) != len(predictions)
        or set(zip(driver["date"], driver["session_id"]))
        != set(zip(predictions["date"], predictions.index))
        or set(scenarios["date"]) != set(vehicle_counts)
    ):
        raise ValueError("The saved greedy schedules or scenarios differ from the test cohort.")

    daily = pd.read_csv(experiment.results / "daily_results.csv")
    expected_pairs = {(method, date) for method in METHOD_LABELS for date in vehicle_counts}
    if (
        len(daily) != len(expected_pairs)
        or set(zip(daily["method"], daily["date"])) != expected_pairs
        or not daily["eligible_vehicle_count"].eq(daily["date"].map(vehicle_counts)).all()
    ):
        raise ValueError("The saved daily results differ from the test cohort.")

    verify_controls(experiment.results, driver, ml)
    selections = verify_selections(experiment.results, daily)
    comparison = pd.read_csv(experiment.results / "comparison.csv")
    verify_comparison(experiment, comparison, daily)
    return DemoData(
        experiment=experiment, performance=performance, selections=selections,
        vehicle_counts=vehicle_counts, comparison=comparison, daily=daily, predictions=predictions,
        ml_schedules=ml, driver_schedules=driver, scenarios=scenarios,
    )
