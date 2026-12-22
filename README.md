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

## Stage 3 — ML departure-time prediction

The prediction target is the number of minutes between the 10:00 local planning time and the actual departure. The script reconstructs the eligible cohort from Stage 1 and verifies that every date and session ID matches the revised Stage 2 baseline roster.

### Reproduce the ML evaluation

Run from the repository root after generating the Stage 1 and Stage 2 files. The evaluation was verified using Python 3.14.5, pandas 3.0.3, scikit-learn 1.9.0, NumPy 2.5.1, SciPy 1.18.0, and joblib 1.5.3.

```bash
python -m pip install scikit-learn==1.9.0 numpy==2.5.1 scipy==1.18.0 joblib==1.5.3
python scripts/departure_prediction.py
```

### Chronological date splits

The first 70% of dates (rounded down) are used for training, the next 15% (rounded down) for validation, and the remaining dates for testing. Each date belongs to exactly one split.

| Split | Dates | Sessions | Date range |
| --- | ---: | ---: | --- |
| Training | 169 | 2,562 | 2019-03-04 – 2019-11-06 |
| Validation | 36 | 533 | 2019-11-07 – 2020-01-17 |
| Test | 37 | 588 | 2020-01-21 – 2020-03-12 |
| Total | 242 | 3,683 | |

### Features and model selection

The inputs available at planning time are:

- Arrival time in local minutes since midnight.
- Day of the week.
- Driver-stated remaining parking duration in minutes.
- Requested charging energy in kWh.
- User ID.

The pipeline one-hot encodes the day of the week and user ID using categories learned exclusively from the training data. Unseen users are handled with `handle_unknown="ignore"`. Numerical inputs are passed through unchanged. Actual departure is used to construct the target and evaluate predictions. Actual parking duration and departure estimation error are excluded from the model inputs.

Nine Random Forest configurations were fitted on the training split using 200 trees, seed 42, maximum depths of 6, 12 or unlimited, and minimum leaf sizes of 2, 5 or 10. The configuration with the lowest validation MAE was selected (unlimited depth, minimum leaf size 10).

The saved model remains fitted on the training split only. This allows the validation residuals and final test predictions to be generated by the same model. The historical median baseline is the median training target (436.3583 minutes). The driver-stated baseline uses the signed remaining duration from 10:00, including stated departure times that have already passed.

### Evaluation results

MAE and RMSE are reported in minutes. The overestimation percentage is the proportion of predictions strictly greater than the actual remaining parking duration.

| Split | Method | MAE (min) | RMSE (min) | Overestimations |
| --- | --- | ---: | ---: | ---: |
| Validation | Random Forest | 113.92 | 165.29 | 50.09% |
| Validation | Driver-stated | 185.95 | 257.56 | 21.01% |
| Validation | Historical median | 124.74 | 180.71 | 52.35% |
| Test | Random Forest | 125.31 | 245.49 | 46.94% |
| Test | Driver-stated | 216.12 | 330.05 | 20.24% |
| Test | Historical median | 128.28 | 254.09 | 53.06% |

### Generated artifacts

All artifacts are stored locally in `data/processed/departure_prediction/`.

- `random_forest_model.joblib` contains the fitted scikit-learn preprocessing and regression pipeline.
- `split_assignments.csv` records the split and date of every eligible session.
- `predictions.csv` contains the 1,121 validation and test predictions with actual values and both comparison estimates.
- `evaluation_results.csv` contains the validation and held-out test metrics for all three methods.
- `validation_model_selection.csv` records the validation metrics and selected configuration.
- `validation_residuals.csv` contains 533 signed residuals, calculated as actual remaining duration minus predicted duration. These can be added to predicted durations in a future uncertainty simulation.

All split assignments, predictions, evaluation metrics, and residuals were independently verified.

## Stage 4 — ML-integrated greedy charging scheduling

Run the comparison after completing Stages 1–3.

```bash
python scripts/ml_greedy.py
```

Both methods use the same 37 held-out test dates (2020-01-21 through 2020-03-12) and 588 eligible charging sessions, with 11,250.69 kWh of requested energy.

The script loads the saved Random Forest pipeline, split assignments, and departure predictions. It verifies the saved predictions through inference using the same planning-time feature construction as Stage 3. The model is kept as fitted, with its original training-only preprocessing and regression parameters.

For each test date, the driver-stated method schedules using the original stated departures. The ML method substitutes the saved predicted departure timestamps into the same greedy scheduler. Both methods use the Stage 2 tariffs, fixed 6 kW charger power, 60 kW combined limit, half-hour grid, eight-hour horizon, and contiguous-block allocation rules. Actual departures are used by the shared eligibility and outcome simulation functions.

### Held-out test comparison

| Metric | Driver-stated + Greedy | ML-predicted + Greedy |
| --- | ---: | ---: |
| Scheduling instances | 37 | 37 |
| Eligible sessions | 588 | 588 |
| Total electricity cost | USD 1,563.81 | USD 1,455.70 |
| Mean daily peak power | 56.76 kW | 56.76 kW |
| Maximum peak power | 60.00 kW | 60.00 kW |
| Total delivered energy | 8,290.67 kWh | 8,415.13 kWh |
| Total undelivered energy | 2,960.03 kWh | 2,835.56 kWh |
| Energy fulfillment | 73.69% | 74.80% |
| Fully charged vehicles | 346 | 380 |
| Constraint violations | 0 | 0 |

On the held-out cohort, the ML-integrated method reduced cost by 6.91% and undelivered energy by 4.20%. Energy fulfillment increased by 1.11 percentage points, and 34 more vehicles were fully charged.

### Generated comparison files

Outputs are stored locally in `data/processed/ml_greedy/`.

- `charging_schedules.csv` contains all 1,176 vehicle-method schedule and outcome records, including the deadline used for planning.
- `daily_results.csv` contains 74 daily evaluation records (37 dates per method).
- `comparison.csv` summarizes the aggregate results for both methods.

The driver-stated schedules and daily results were verified to match the original Stage 2 baseline on the held-out dates. All schedules, realized objectives, and capacity and deadline checks were independently verified for both methods.

## Stage 5 — Departure scenario simulation under uncertainty

Run the scenario simulation after completing Stages 1–4.

```bash
python scripts/departure_scenarios.py
```

For each of the 37 held-out scheduling dates, the script generates 50 scenarios using the 588 saved Random Forest test predictions. For every vehicle in every scenario, it independently samples one of the 533 validation residuals with replacement using NumPy's seeded random generator (seed 42).

The simulated remaining parking duration is calculated as `max(0, predicted_remaining_min + sampled_residual_min)`. The sampled residual is actual minus predicted remaining duration on a validation session. The simulated departure timestamp is 10:00 local planning time plus this duration. The resulting file contains 29,400 vehicle-scenario records, of which 719 are clipped to zero remaining minutes.

The saved Stage 4 ML-greedy charging blocks are replayed using the shared simulator for each scenario. Departures can truncate charging at their simulated timestamps; the charging schedule, tariff, and power constraints are fixed. A zero-duration scenario retains the vehicle in the batch with zero charging time available. The recorded test departure times are loaded afterward for final recorded-outcome evaluation.

### Expected and recorded test results

The expected total cost and undelivered energy are the sums of the daily means over 50 scenarios. Expected peak power is the mean of the daily instantaneous peak powers across all 1,850 date-scenario evaluations. The maximum observed scenario peak is reported separately.

| Metric | Expected under scenarios | Recorded departures |
| --- | ---: | ---: |
| Total electricity cost | USD 1,426.05 | USD 1,455.70 |
| Mean daily peak power | 55.38 kW | 56.76 kW |
| Maximum observed peak power | 60.00 kW | 60.00 kW |
| Total undelivered energy | 3,074.36 kWh | 2,835.56 kWh |
| Total delivered energy | 8,176.33 kWh | 8,415.13 kWh |
| Energy fulfillment | 72.67% | 74.80% |
| Fully charged vehicles (expected count or recorded count) | 358.98 | 380 |
| Constraint violations | 0 | 0 |

### Reusable scenario files

The generated outputs are stored in `data/processed/departure_scenarios/`.

- `departure_scenarios.csv` is the common scenario input for subsequent scheduling comparisons. The unique key is `date`, `scenario_id`, and `session_id`. Scenario IDs run from 1 to 50 on every date. Each row includes the predicted duration, sampled residual and its validation-session source, and simulated departure timestamp. Later methods can read this exact file with `load_scenarios` in `scripts/departure_scenarios.py`.
- `scenario_daily_results.csv` contains all 1,850 evaluations of the fixed ML-greedy schedules.
- `expected_daily_results.csv` contains the 37 daily expectations alongside recorded-outcome metrics.
- `summary.csv` contains aggregate expected and recorded results.
- `example_scenario.csv` shows the detailed vehicle-level predictions, sampled residuals, departures, fixed blocks, and simulated energy and cost outcomes for January 21, 2020, scenario 1.

All scenario draws, non-negative durations, daily objectives, and recorded-outcome comparisons were independently verified. The model, prediction files, validation residuals and Stage 4 schedules were preserved.
