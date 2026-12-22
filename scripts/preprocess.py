"""Clean ACN-Data charging sessions and create the Stage 1 CSV."""

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/raw/ACN_Data_Caltech_2019_2021.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/ACN_Data_Caltech_2019_2021_cleaned.csv"
TIMEZONE = "America/Los_Angeles"
TIME_FORMAT = "%a, %d %b %Y %H:%M:%S GMT"

SESSION_FIELDS = {
    "sessionID": "session_id",
    "userID": "user_id",
    "stationID": "station_id",
    "siteID": "site_id",
    "clusterID": "cluster_id",
    "connectionTime": "connection_time",
    "disconnectTime": "actual_departure_time",
}
INPUT_FIELDS = {
    "requestedDeparture": "driver_stated_departure_time",
    "kWhRequested": "requested_energy_kwh",
    "modifiedAt": "user_input_timestamp",
}
ID_COLUMNS = ["session_id", "user_id", "station_id", "site_id", "cluster_id"]
SESSION_TIME_COLUMNS = ["connection_time", "actual_departure_time"]
INPUT_TIME_COLUMNS = ["driver_stated_departure_time", "user_input_timestamp"]


def preprocess(input_path, output_path):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The output path must be different from the raw input path.")

    with input_path.open(encoding="utf-8") as file:
        records = json.load(file)["_items"]

    sessions = (
        pd.DataFrame(records)
        .reindex(columns=[*SESSION_FIELDS, "userInputs"])
        .rename(columns=SESSION_FIELDS)
    )
    sessions.index.name = "session_row"
    original_count = len(sessions)

    # Preserve identifiers as strings, including leading zeros.
    for column in ID_COLUMNS:
        sessions[column] = sessions[column].astype("string").str.strip().replace("", pd.NA)

    raw_duplicate_ids = int(
        sessions.loc[sessions["session_id"].notna(), "session_id"].duplicated().sum()
    )
    raw_duplicate_records = original_count - len(
        {json.dumps(record, sort_keys=True) for record in records}
    )
    raw_missing = sessions[list(SESSION_FIELDS.values())].isna().sum().to_dict()

    for column in SESSION_TIME_COLUMNS:
        sessions[column] = pd.to_datetime(
            sessions[column], format=TIME_FORMAT, errors="coerce", utc=True
        )

    # Expand each input into its own row and retain its original session index.
    inputs = (
        sessions[["connection_time", "userInputs"]]
        .reset_index()
        .explode("userInputs", ignore_index=True)
    )
    input_present = inputs["userInputs"].map(lambda value: isinstance(value, dict))
    input_details = (
        pd.json_normalize(
            [value if isinstance(value, dict) else {} for value in inputs["userInputs"]]
        )
        .reindex(columns=INPUT_FIELDS)
        .rename(columns=INPUT_FIELDS)
    )
    inputs = pd.concat([inputs.drop(columns="userInputs"), input_details], axis=1)
    input_columns = list(INPUT_FIELDS.values())

    # Count missing nested values per session before validating candidate inputs.
    raw_missing.update(
        inputs[input_columns].isna().groupby(inputs["session_row"]).all().sum().to_dict()
    )
    raw_missing["userInputs"] = original_count - inputs.loc[
        input_present, "session_row"
    ].nunique()

    for column in INPUT_TIME_COLUMNS:
        inputs[column] = pd.to_datetime(
            inputs[column], format=TIME_FORMAT, errors="coerce", utc=True
        )
    inputs["requested_energy_kwh"] = pd.to_numeric(
        inputs["requested_energy_kwh"], errors="coerce"
    )
    energy = inputs["requested_energy_kwh"]

    # A valid input has all three required values, finite positive energy,
    # and an estimated departure strictly after the connection time.
    complete_input = (
        inputs[input_columns].notna().all(axis=1) & energy.abs().lt(float("inf"))
    )
    positive_energy = complete_input & energy.gt(0)
    valid_input = positive_energy & (
        inputs["driver_stated_departure_time"] > inputs["connection_time"]
    )
    earliest_inputs = (
        inputs.loc[valid_input]
        .sort_values("user_input_timestamp", kind="stable")
        .drop_duplicates(subset="session_row", keep="first")
        .set_index("session_row")
    )

    # Apply filters in order so each removed session has one reported reason.
    rules = [
        (
            "Missing user inputs",
            sessions.index.isin(inputs.loc[input_present, "session_row"]),
        ),
        (
            "Missing or invalid session identifiers",
            sessions[ID_COLUMNS].notna().all(axis=1),
        ),
        (
            "Missing or invalid session timestamps",
            sessions[SESSION_TIME_COLUMNS].notna().all(axis=1),
        ),
        (
            "Non-positive actual parking duration",
            sessions["actual_departure_time"] > sessions["connection_time"],
        ),
        (
            "Missing or invalid required user input values",
            sessions.index.isin(inputs.loc[complete_input, "session_row"]),
        ),
        (
            "Non-positive requested energy",
            sessions.index.isin(inputs.loc[positive_energy, "session_row"]),
        ),
        (
            "Non-positive estimated parking duration",
            sessions.index.isin(earliest_inputs.index),
        ),
    ]
    keep = pd.Series(True, index=sessions.index)
    removed = {}
    for reason, valid in rules:
        removed[reason] = int((keep & ~valid).sum())
        keep &= valid

    cleaned = sessions.loc[keep, list(SESSION_FIELDS.values())].join(
        earliest_inputs[input_columns]
    )

    # Keep the first usable record for each session ID.
    removed["Duplicate session IDs"] = int(cleaned["session_id"].duplicated().sum())
    cleaned = cleaned.drop_duplicates(subset="session_id", keep="first").copy()

    # Calculate elapsed times in UTC to account for daylight saving transitions.
    # Actual departure, actual duration and error are outcomes for future evaluation.
    cleaned["actual_parking_duration_min"] = (
        cleaned["actual_departure_time"] - cleaned["connection_time"]
    ).dt.total_seconds() / 60
    cleaned["estimated_parking_duration_min"] = (
        cleaned["driver_stated_departure_time"] - cleaned["connection_time"]
    ).dt.total_seconds() / 60
    cleaned["departure_estimation_error_min"] = (
        cleaned["actual_departure_time"] - cleaned["driver_stated_departure_time"]
    ).dt.total_seconds() / 60

    for column in SESSION_TIME_COLUMNS + INPUT_TIME_COLUMNS:
        cleaned[column] = cleaned[column].dt.tz_convert(TIMEZONE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    print(f"Original sessions: {original_count:,}")
    print("Removed sessions (one reason per record):")
    for reason, count in removed.items():
        print(f"  {reason}: {count:,}")
    print(f"Total removed: {sum(removed.values()):,}")
    print(f"Final usable sessions: {len(cleaned):,}")
    print("Original missing values (per session):")
    for column, count in raw_missing.items():
        print(f"  {column}: {count:,}")
    print("Cleaned missing values (per column):")
    print(cleaned.isna().sum().to_string())
    print(f"Original exact duplicate records: {raw_duplicate_records:,}")
    print(f"Original duplicate session IDs: {raw_duplicate_ids:,}")
    print(f"Cleaned duplicate session IDs: {cleaned['session_id'].duplicated().sum():,}")
    print(f"Cleaned exact duplicate records: {cleaned.duplicated().sum():,}")

    if not cleaned.empty:
        error = cleaned["departure_estimation_error_min"]
        early_count = int(error.lt(0).sum())
        print(f"Connection date range ({TIMEZONE}):")
        print(f"  {cleaned['connection_time'].min()} to {cleaned['connection_time'].max()}")
        print(f"Latest actual departure: {cleaned['actual_departure_time'].max()}")
        print(f"Mean absolute departure estimation error: {error.abs().mean():.4f} minutes")
        print(f"Departed earlier than stated: {early_count:,} ({early_count / len(cleaned):.2%})")

    print(f"Saved CSV: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    preprocess(args.input, args.output)


if __name__ == "__main__":
    main()
