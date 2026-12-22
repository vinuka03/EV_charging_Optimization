# Multi-Objective Electric Vehicle Charging Scheduling Under Uncertainty Using Machine Learning and Genetic Algorithms

This Computational Intelligence coursework project investigates EV charging scheduling to minimize electricity cost, peak power demand, and undelivered charging energy.

## Stage 1 — Dataset cleaning and preprocessing

### Dataset source

The project uses a supplied JSON export of the Caltech charging site from [ACN-Data](https://ev.caltech.edu/dataset), a public dataset for EV charging research.

The supplied file is named `ACN_Data_Caltech_2019_2021.json`. Its embedded metadata identifies the site as `caltech`, with the following query bounds and filter.

| Parameter | Value |
| --- | --- |
| Start (UTC) | 2019-03-01 16:00:00 |
| End (UTC) | 2021-03-01 16:00:00 |
| Minimum delivered energy | None |
| Charging sessions | 11,522 |

For exact reproduction, use the original supplied export with the SHA-256 checksum below.

```text
b019b3242b2138d53d6faea3e631dd80786fe438a161c096b4b3a6d4f1f489cb
```

The raw JSON and generated CSV are stored locally in Git-ignored directories.

### Project structure

```text
data/
  raw/
    ACN_Data_Caltech_2019_2021.json
  processed/
    ACN_Data_Caltech_2019_2021_cleaned.csv
scripts/
  preprocess.py
```

### Reproduce the cleaned dataset

The preprocessing was verified using Python 3.14.5 and pandas 3.0.3.

From the repository root, create the local folders and install pandas in a virtual environment.

```bash
mkdir -p data/raw data/processed
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas==3.0.3
```

Place the supplied JSON in `data/raw/ACN_Data_Caltech_2019_2021.json`, then run the preprocessing script.

```bash
python scripts/preprocess.py
```

The script writes `data/processed/ACN_Data_Caltech_2019_2021_cleaned.csv` and prints validation statistics. It also accepts `--input` and `--output` paths.

### Preprocessing method

- Extract charging sessions from the JSON's `_items` array and flatten their `userInputs` records.
- Select the earliest valid user input by `modifiedAt`, requiring a departure estimate, input timestamp, finite positive requested energy, and a stated departure after connection.
- Remove sessions with missing essential fields, invalid timestamps, non-positive parking durations, or duplicate session IDs.
- Preserve identifiers as strings and convert timestamps to `America/Los_Angeles`, accounting for daylight saving time.
- Calculate actual and estimated parking durations in minutes and the signed departure estimation error (actual departure minus driver-stated departure).

Actual parking duration, actual departure time and departure estimation error are outcome variables for later evaluation. Delivered energy is excluded from this dataset.

### Verified results

| Metric | Value |
| --- | ---: |
| Original sessions | 11,522 |
| Removed sessions | 1,737 |
| Usable sessions | 9,785 |
| Output columns | 13 |
| Missing values in output | 0 |
| Duplicate sessions | 0 |
| Mean absolute departure estimation error | 181.4055 minutes |
| Vehicles departing earlier than stated | 3,433 (35.08%) |

All removals were due to missing user inputs and user IDs. The connection date range in Los Angeles time runs from 2019-03-01 08:24:15 to 2021-03-01 07:58:58.

Estimated parking duration is measured from connection time. This criterion retains 27 sessions where the stated departure precedes the user input timestamp, with a positive estimated parking duration.

The generated CSV was independently checked against all original sessions, including earliest input selection, local time offsets, and calculated durations. A second run with the same source file produced a byte-identical CSV.
