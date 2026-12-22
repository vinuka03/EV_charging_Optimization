"""Stage 3: predict remaining parking duration at the 10:00 morning batch."""

import argparse
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from charging_simulation import TIMEZONE, TIMESTAMP_COLUMNS, daily_instances


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/processed/ACN_Data_Caltech_2019_2021_cleaned.csv"
DEFAULT_BASELINE = PROJECT_ROOT / "data/processed/baseline/charging_schedules.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/departure_prediction"
RANDOM_SEED = 42
N_TREES = 200
NUMERIC_FEATURES = [
    "arrival_minutes_since_midnight",
    "driver_stated_remaining_min",
    "requested_energy_kwh",
]
CATEGORICAL_FEATURES = ["day_of_week", "user_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "actual_remaining_min"


def build_features(data):
    """Construct the same five planning-time inputs for training and inference."""
    arrival = data["connection_time"]
    return pd.DataFrame({
        "arrival_minutes_since_midnight": (
            arrival.dt.hour * 60 + arrival.dt.minute + arrival.dt.second / 60
        ),
        "driver_stated_remaining_min": (
            data["driver_stated_departure_time"] - data["planning_time"]
        ).dt.total_seconds() / 60,
        "requested_energy_kwh": data["requested_energy_kwh"],
        "day_of_week": data["planning_time"].dt.dayofweek,
        "user_id": data["user_id"],
    }, index=data.index)


def prepare_dataset(input_path, baseline_path):
    """Use exactly the same morning-batch sessions as the verified baseline."""
    sessions = pd.read_csv(
        input_path,
        usecols=[
            "session_id", "user_id", "requested_energy_kwh", *TIMESTAMP_COLUMNS
        ],
        dtype={"session_id": str, "user_id": str},
    )
    for column in TIMESTAMP_COLUMNS:
        sessions[column] = pd.to_datetime(
            sessions[column], utc=True
        ).dt.tz_convert(TIMEZONE)

    batches = [
        eligible.assign(date=planning.date().isoformat(), planning_time=planning)
        for planning, eligible in daily_instances(sessions)
    ]
    data = pd.concat(batches, ignore_index=True)
    data = data.sort_values(["date", "session_id"]).reset_index(drop=True)

    # Cross-check the cohort against Stage 2 using only its date and session ID.
    # Scheduling outcomes are not loaded into the ML dataset.
    roster = pd.read_csv(
        baseline_path, usecols=["date", "session_id"], dtype=str
    )
    expected_pairs = set(zip(data["date"], data["session_id"]))
    baseline_pairs = set(zip(roster["date"], roster["session_id"]))
    if len(roster) != len(data) or expected_pairs != baseline_pairs:
        raise ValueError("The reconstructed ML cohort differs from the baseline roster.")

    data[FEATURES] = build_features(data)

    # Actual departure is the supervised learning target and evaluation outcome.
    data[TARGET] = (
        data["actual_departure_time"] - data["planning_time"]
    ).dt.total_seconds() / 60
    return data


def assign_date_splits(data):
    """Assign chronological whole dates; the test split receives the remainder."""
    dates = sorted(data["date"].unique())
    train_count = int(len(dates) * 0.70)
    validation_count = int(len(dates) * 0.15)
    date_groups = {
        "train": dates[:train_count],
        "validation": dates[train_count:train_count + validation_count],
        "test": dates[train_count + validation_count:],
    }
    date_to_split = {
        date: split for split, members in date_groups.items() for date in members
    }
    return data.assign(split=data["date"].map(date_to_split))


def make_model(max_depth, min_samples_leaf):
    # Handle unseen users without using validation or test categories during fit.
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    regressor = RandomForestRegressor(
        n_estimators=N_TREES,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    return Pipeline([("preprocessing", preprocessing), ("regressor", regressor)])


def metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    return {
        "mae_min": mean_absolute_error(actual, predicted),
        "rmse_min": root_mean_squared_error(actual, predicted),
        "overestimation_pct": 100 * np.mean(predicted > actual),
    }


def select_model(train, validation):
    """Select the lowest validation MAE among a small fixed parameter grid."""
    best_model = None
    best_mae = float("inf")
    best_index = None
    comparison = []

    for max_depth, min_samples_leaf in product([6, 12, None], [2, 5, 10]):
        model = make_model(max_depth, min_samples_leaf)
        model.fit(train[FEATURES], train[TARGET])
        predicted = model.predict(validation[FEATURES])
        scores = metrics(validation[TARGET], predicted)
        comparison.append({
            "n_estimators": N_TREES,
            "max_depth": max_depth if max_depth is not None else "unlimited",
            "min_samples_leaf": min_samples_leaf,
            **scores,
        })
        if scores["mae_min"] < best_mae:
            best_mae = scores["mae_min"]
            best_model = model
            best_index = len(comparison) - 1

    selection = pd.DataFrame(comparison)
    selection["selected"] = selection.index == best_index
    return best_model, selection


def evaluate_model(model, data, split, historical_median):
    predicted = model.predict(data[FEATURES])
    predictions = data[[
        "date", "session_id", "split", "planning_time",
        "actual_departure_time", "driver_stated_departure_time",
        TARGET, "driver_stated_remaining_min",
    ]].copy()
    predictions["predicted_remaining_min"] = predicted
    predictions["predicted_departure_time"] = (
        predictions["planning_time"] + pd.to_timedelta(predicted, unit="min")
    )
    predictions["historical_median_remaining_min"] = historical_median

    # The stated estimate is the signed duration relative to 10:00, including
    # estimates that have already passed. The historical median is training-only.
    estimates = {
        "random_forest": predicted,
        "driver_stated": data["driver_stated_remaining_min"],
        "historical_median": np.full(len(data), historical_median),
    }
    results = [
        {
            "split": split,
            "method": method,
            "date_count": data["date"].nunique(),
            "session_count": len(data),
            **metrics(data[TARGET], values),
        }
        for method, values in estimates.items()
    ]
    return predictions, results


def run_prediction(input_path, baseline_path, output_dir):
    data = assign_date_splits(prepare_dataset(input_path, baseline_path))
    train = data.loc[data["split"] == "train"]
    validation = data.loc[data["split"] == "validation"]
    test = data.loc[data["split"] == "test"]

    # Retain the selected training-only fitted pipeline so validation residuals
    # come from the same model used for the final held-out test evaluation.
    model, selection = select_model(train, validation)
    historical_median = train[TARGET].median()
    validation_predictions, validation_results = evaluate_model(
        model, validation, "validation", historical_median
    )
    test_predictions, test_results = evaluate_model(
        model, test, "test", historical_median
    )
    predictions = pd.concat(
        [validation_predictions, test_predictions], ignore_index=True
    )
    results = pd.DataFrame(validation_results + test_results)

    residuals = validation_predictions[[
        "date", "session_id", "split", "planning_time", TARGET,
        "predicted_remaining_min",
    ]].copy()
    # Future simulated durations can be formed by adding this signed residual.
    residuals["residual_min"] = residuals[TARGET] - residuals["predicted_remaining_min"]

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "random_forest_model.joblib")
    data[["date", "session_id", "split"]].to_csv(
        output_dir / "split_assignments.csv", index=False
    )
    predictions.to_csv(output_dir / "predictions.csv", index=False, float_format="%.10f")
    results.to_csv(output_dir / "evaluation_results.csv", index=False, float_format="%.10f")
    selection.to_csv(
        output_dir / "validation_model_selection.csv", index=False, float_format="%.10f"
    )
    residuals.to_csv(
        output_dir / "validation_residuals.csv", index=False, float_format="%.10f"
    )

    print(f"Cohort: {len(data):,} sessions across {data['date'].nunique()} dates")
    for split, frame in [("Train", train), ("Validation", validation), ("Test", test)]:
        unseen = (~frame["user_id"].isin(train["user_id"])).sum()
        print(
            f"{split}: {frame['date'].nunique()} dates, {len(frame):,} sessions "
            f"({frame['date'].min()} to {frame['date'].max()}), "
            f"{unseen:,} sessions with unseen user IDs"
        )
    print(f"Historical median (training): {historical_median:.4f} minutes")
    print("Selected model:")
    print(selection.loc[selection["selected"]].to_string(index=False))
    print("Validation and held-out test results:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved {len(residuals):,} validation residuals and {len(predictions):,} predictions.")
    print(f"Saved artifacts to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_prediction(args.input, args.baseline, args.output_dir)


if __name__ == "__main__":
    main()
