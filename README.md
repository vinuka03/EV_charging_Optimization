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

## Stage 2 — Baseline greedy charging scheduling

Run the baseline with the Stage 1 cleaned CSV available in `data/processed/`.

```bash
python scripts/baseline_greedy.py
```

The greedy scheduler is in `scripts/baseline_greedy.py`. The shared instance construction, tariff calculation, and outcome simulation are in `scripts/charging_simulation.py`. The command accepts optional `--input` and `--output-dir` arguments.

### Simulation configuration

| Parameter | Value |
| --- | --- |
| Planning time (Los Angeles) | 10:00 a.m. daily |
| Minimum eligible vehicles | 10 |
| Planning horizon | 8 hours (until 18:00) |
| Slot duration | 30 minutes |
| Charging power per vehicle | 6 kW |
| Combined power limit | 60 kW |
| Illustrative tariff, 10:00–12:00 | USD 0.30/kWh |
| Illustrative tariff, 12:00–15:00 | USD 0.10/kWh |
| Illustrative tariff, 15:00–18:00 | USD 0.30/kWh |

Each day is an independent morning batch. A session is eligible when the vehicle connected on that same Los Angeles calendar day, remains connected at 10:00, and submitted its user input by 10:00. Every eligible vehicle starts with its full requested energy outstanding. The instances are grouped by local connection date, so each unique session can appear in at most one instance.

The greedy method processes vehicles in ascending order of stated departure time, breaking ties by session ID. It evaluates contiguous blocks starting on the half-hour grid, maximizing scheduled energy up to the request and stated-departure deadline. Among blocks delivering equal energy, it selects the lowest cost, then the earliest start. An already overdue vehicle receives the earliest feasible start and charges as much as possible within that contiguous block and the horizon.

The final slot of a block may be partial to meet the exact requested energy or stated-departure deadline. Charging always occurs at 6 kW, and the combined instantaneous power may reach at most 60 kW.

Actual departure times establish eligibility and evaluate the fixed schedule after planning. The scheduler receives only the session ID, stated departure, and requested energy. In the simulation, charging stops at actual departure, including departures midway through a slot. The electricity cost reflects energy actually delivered at the applicable tariff, peak power is the maximum instantaneous combined power, and undelivered energy is requested energy minus delivered energy. Released capacity is left unused.

### Verified baseline results

| Metric | Value |
| --- | ---: |
| Scheduling instances | 242 |
| Vehicle-instance records | 3,683 |
| Distinct charging sessions | 3,683 |
| Duplicate session records | 0 |
| Vehicles per instance (minimum/mean/median/maximum) | 10 / 15.22 / 15 / 25 |
| Total requested energy | 67,982.82 kWh |
| Total delivered energy | 51,567.40 kWh |
| Total electricity cost | USD 9,710.98 |
| Maximum daily peak power | 60 kW |
| Mean daily peak power | 55.44 kW |
| Total undelivered energy | 16,415.42 kWh |
| Percentage of requested energy delivered | 75.85% |
| Fully charged sessions | 2,289 |
| Unscheduled sessions | 0 |
| Constraint violations | 0 |

The qualifying instances range from 2019-03-04 through 2020-03-12.

The initial baseline admitted vehicles that had connected on earlier days. Its 3,800 vehicle-instance records included 27 distinct sessions appearing across multiple days, accounting for 39 extra occurrences. The same-day rule excludes 108 prior-day arrivals and removes the 2019-10-08 instance, which now has nine eligible vehicles. All 3,683 remaining sessions are globally unique.

### Generated CSV files

All baseline outputs are generated locally under `data/processed/baseline/`.

- `daily_results.csv` contains the objectives, vehicle counts, and constraint checks for each qualifying day.
- `charging_schedules.csv` contains every eligible session and its planned block, actual charging outcome, requested/delivered/undelivered energy, and cost. Blank charging timestamps indicate that a block was absent or no energy was delivered.
- `example_timetable.csv` contains all 16 slots for 2019-03-04, with tariffs, planned and actual power and energy, costs, and the relevant session IDs.
