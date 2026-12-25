"""Separate Version 4 departure experiment and recorded-outcome greedy comparison."""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error,
)

import charging_simulation as sim
import departure_prediction as original
import ml_greedy
from baseline_greedy import greedy_schedule


DEFAULT_OUTPUT = original.DEFAULT_OUTPUT.with_name("departure_prediction_v4")
HISTORY = ["median_min", "completed_visits", "noon_rate"]
ESTIMATES = {
    "version_4": "predicted_remaining_min",
    "original_rf": "original_rf_remaining_min",
    "driver_stated": "driver_stated_remaining_min",
    "training_median": "historical_median_remaining_min",
    "driver_median": "median_min",
}


def load_split(roster, split):
    """Read only the selected Stage 3 sessions, preserving string IDs and fit order."""
    members = roster.loc[roster["split"] == split]
    ids = set(members["session_id"])
    with original.DEFAULT_INPUT.open(encoding="utf-8", newline="") as source:
        header = next(csv.reader(source))
        if header[0] != "session_id":
            raise ValueError("Expected the session ID first in the cleaned CSV.")
        rows = csv.reader(line for line in source if line.partition(",")[0].strip('"') in ids)
        sessions = pd.DataFrame(rows, columns=header)
    data = members.merge(sessions, on="session_id", validate="one_to_one")
    if len(data) != len(members):
        raise ValueError(f"Missing cleaned sessions in {split}.")
    data = data.sort_values(["date", "session_id"]).reset_index(drop=True)
    for column in sim.TIMESTAMP_COLUMNS:
        data[column] = pd.to_datetime(data[column], utc=True, format="mixed").dt.tz_convert(sim.TIMEZONE)
    data["planning_time"] = pd.to_datetime(data["date"] + " 10:00").dt.tz_localize(sim.TIMEZONE)
    data["requested_energy_kwh"] = data["requested_energy_kwh"].astype(float)
    data[original.TARGET] = (
        data["actual_departure_time"] - data["planning_time"]
    ).dt.total_seconds() / 60
    return data


def driver_history(completed):
    """Summarize completed training visits and the fallback for a first visit."""
    stats = completed.groupby("user_id").agg(
        median_min=(original.TARGET, "median"),
        completed_visits=(original.TARGET, "size"),
        noon_rate=("by_noon", "mean"),
    )
    fallback = {
        "median_min": completed[original.TARGET].median() if len(completed) else 0.0,
        "completed_visits": 0,
        "noon_rate": completed["by_noon"].mean() if len(completed) else 0.0,
    }
    return stats, fallback


def features(batch, history):
    stats, fallback = history
    inputs = original.build_features(batch)
    return inputs.join(stats, on="user_id").fillna(fallback)


def fit_version4(train, reference):
    train = train.assign(by_noon=train[original.TARGET] <= 120)
    batches = []
    for planning_time, batch in train.groupby("planning_time"):
        completed = train.loc[train["actual_departure_time"] < planning_time]
        batches.append(features(batch, driver_history(completed)))
    design = pd.concat(batches).loc[train.index]

    model = clone(reference)
    preprocessing, forest = model.steps[0][1], model.steps[1][1]
    name, transform, columns = preprocessing.transformers[0]
    preprocessing.transformers[0] = (name, transform, list(columns) + HISTORY)
    forest.set_params(criterion="absolute_error")
    model.fit(design, train[original.TARGET])
    return model, driver_history(train)


def predict(batch, model, reference, frozen):
    inputs = features(batch, frozen)
    result = batch[["date", "session_id", "split", "planning_time",
                    "actual_departure_time", "driver_stated_departure_time", original.TARGET]].copy()
    result[HISTORY] = inputs[HISTORY]
    result["driver_stated_remaining_min"] = inputs["driver_stated_remaining_min"]
    result["historical_median_remaining_min"] = frozen[1]["median_min"]
    result["original_rf_remaining_min"] = reference.predict(inputs[original.FEATURES])
    result["predicted_remaining_min"] = model.predict(inputs)
    result["predicted_departure_time"] = (
        batch["planning_time"] + pd.to_timedelta(result["predicted_remaining_min"], unit="min")
    )
    return result


def evaluate(predictions):
    actual = predictions[original.TARGET]
    returning = predictions["completed_visits"] > 0
    noon = actual <= 120
    rows = []
    for method, column in ESTIMATES.items():
        estimate = predictions[column]
        error = (actual - estimate).abs()
        rows.append({
            "split": predictions["split"].iloc[0], "method": method,
            "sessions": len(actual), "mae_min": error.mean(),
            "median_absolute_error_min": median_absolute_error(actual, estimate),
            "rmse_min": root_mean_squared_error(actual, estimate),
            "r2": r2_score(actual, estimate),
            **{f"within_{limit}_pct": 100 * error.le(limit).mean() for limit in (30, 60, 120)},
            "returning_sessions": returning.sum(), "returning_mae_min": error[returning].mean(),
            "unseen_sessions": (~returning).sum(), "unseen_mae_min": error[~returning].mean(),
            "by_noon_sessions": noon.sum(), "by_noon_mae_min": error[noon].mean(),
        })
    return pd.DataFrame(rows)


def compare_greedy(test, predictions):
    days = []
    for time, batch in test.groupby("planning_time"):
        slots = sim.make_slots(time)
        for method in ("original_rf", "version_4", "driver_median"):
            minutes = predictions.loc[batch.index, ESTIMATES[method]]
            planning = batch[sim.SCHEDULER_COLUMNS].copy()
            planning["driver_stated_departure_time"] = time + pd.to_timedelta(minutes, unit="min")
            deadlines = planning.set_index("session_id")["driver_stated_departure_time"].to_dict()
            schedule = greedy_schedule(planning, slots)
            daily, _, _ = sim.simulate_schedule(batch, slots, schedule, planning_deadlines=deadlines)
            daily["overdue_vehicle_count"] = sum(deadline <= time for deadline in deadlines.values())
            days.append({"method": method, **daily})

    daily = pd.DataFrame(days)
    comparison = ml_greedy.summarize_comparison(daily)
    saved = pd.read_csv(ml_greedy.DEFAULT_OUTPUT / "comparison.csv").set_index("method")
    np.testing.assert_allclose(
        comparison.set_index("method").loc["original_rf"].astype(float),
        saved.loc[ml_greedy.ML_METHOD].astype(float), rtol=0, atol=1e-6,
    )
    return daily, comparison


def run(output):
    if output.exists():
        raise FileExistsError(f"Choose a new --output-dir to preserve {output}")
    source = original.DEFAULT_OUTPUT
    roster = pd.read_csv(source / "split_assignments.csv", dtype=str)
    chronological = original.assign_date_splits(roster)
    if not roster.equals(chronological) or roster["session_id"].duplicated().any():
        raise ValueError("Expected the original chronological session roster.")
    for split, dates, count in [("train", 169, 2562), ("validation", 36, 533), ("test", 37, 588)]:
        rows = roster.loc[roster["split"] == split]
        if len(rows) != count or rows["date"].nunique() != dates:
            raise ValueError(f"Unexpected {split} cohort.")

    train = load_split(roster, "train")
    validation = load_split(roster, "validation")
    if train["actual_departure_time"].max() >= validation["planning_time"].min():
        raise ValueError("Training visits are still open at validation planning time.")
    reference = joblib.load(source / "random_forest_model.joblib")
    model, frozen = fit_version4(train, reference)
    valid = predict(validation, model, reference, frozen)
    residuals = valid[["date", "session_id", "split", "planning_time",
                       original.TARGET, "predicted_remaining_min"]].copy()
    residuals["residual_min"] = valid[original.TARGET] - valid["predicted_remaining_min"]
    mae = mean_absolute_error(valid[original.TARGET], valid["predicted_remaining_min"])
    print(f"Version 4 validation MAE: {mae:.8f} min", flush=True)
    if round(mae, 2) != 94.13:
        raise ValueError("Validation MAE differs from 94.13. Stopping before test evaluation.")

    test = load_split(roster, "test")
    held_out = predict(test, model, reference, frozen)
    predictions = pd.concat([valid, held_out], ignore_index=True)
    saved = pd.read_csv(source / "predictions.csv").set_index("session_id")
    np.testing.assert_allclose(
        predictions["original_rf_remaining_min"],
        saved.loc[predictions["session_id"], "predicted_remaining_min"], rtol=0, atol=1e-8,
    )
    evaluation = pd.concat([evaluate(valid), evaluate(held_out)], ignore_index=True)
    daily, comparison = compare_greedy(test, held_out)

    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, output / "random_forest_model.joblib")
    stats, fallback = frozen
    stats.to_csv(output / "driver_history.csv")
    pd.DataFrame([fallback]).to_csv(output / "fallback.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    residuals.to_csv(output / "validation_residuals.csv", index=False)
    evaluation.to_csv(output / "evaluation_results.csv", index=False)
    daily.to_csv(output / "greedy_daily_results.csv", index=False)
    comparison.to_csv(output / "greedy_comparison.csv", index=False)
    print(evaluation.to_string(index=False))
    print(comparison.to_string(index=False))
    print(f"Saved Version 4 experiment to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output_dir)
