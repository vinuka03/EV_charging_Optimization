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

## Stage 6 — NSGA-II charging optimization under uncertainty

The implementation uses the existing 37 held-out dates, 588 vehicle sessions and 50 persisted departure scenarios per date. The original Stage 4 schedules supply the driver-stated and ML-predicted greedy controls.

### Reproduce the evaluation

After completing Stages 1–5, run the single-day smoke test and then the full evaluation.

```bash
python scripts/optimize_charging.py --date 2020-01-21
python scripts/optimize_charging.py
```

`scripts/nsga2.py` implements integer NSGA-II and the vectorized scenario objectives using NumPy. `scripts/optimize_charging.py` loads the common scenarios, schedules the four methods and replays each selected schedule with the original charging simulator.

### Chromosome, capacity and objectives

Each gene refers to a vehicle in ascending session-ID order for its daily instance. Gene 0 denotes no allocation; genes 1–16 represent the half-hour charging start times from 10:00 through 17:30. A scheduled block charges at 6 kW for the requested duration, capped at 18:00, with a partial final slot when required. Charging stops at the simulated departure in each scenario. The planned schedule respects the combined 60 kW capacity, so the realized power also respects the limit.

Of the original ML-greedy charging blocks, 517 of 588 can be represented exactly by this chromosome. Only six entire daily schedules are representable, and their exact chromosomes are used as initial population seeds. Previous greedy blocks shortened by a stated or predicted departure deadline or by capacity cannot be represented by the full-duration start-gene scheme.

For the scenario-aware greedy control, vehicles are ordered by their ML-predicted departures, with ties broken by session ID. Each vehicle receives a feasible start that maximizes expected delivered energy across the 50 scenarios, with expected cost and earlier starts breaking ties. It uses the same full-duration chromosome and capacity rules as NSGA-II and seeds every daily population.

NSGA-II minimizes expected electricity cost, expected instantaneous daily peak and expected undelivered energy, using the following fixed configuration.

| Parameter | Value |
| --- | --- |
| Population size | 100 |
| Generations | 100 |
| Random seed | 42, reset for each independent date |
| Selection | Binary tournament, nondomination rank and crowding distance |
| Crossover | Uniform integer crossover, probability 0.90 per pair |
| Mutation | Random integer reset, probability 1/number of vehicles per gene |
| Capacity repair | Move a conflicting start to the nearest feasible slot or set it to 0 |

The evaluator precomputes each vehicle/start choice's expected energy and cost and scenario-specific slot occupancy. Its vectorized objective calculation reproduces the shared simulator, including partial charging and the tariff intersections.

### Daily schedule selection

The three expected objectives are min-max normalized across the final nondominated front. Among Pareto solutions whose expected undelivered energy is at most the original ML-greedy baseline, the solution with the smallest equally weighted mean normalized score is selected. Ties favor lower unmet energy, cost, peak and solution index, in that order. A date with no eligible Pareto solution retains its original ML-greedy schedule.

All 37 selected schedules met the expected fulfillment requirement, and zero baseline schedules were retained. Recorded test departures are loaded only after every daily optimization and schedule selection is finished.

### Expected scenario performance

| Metric | Driver-stated + Greedy | ML + Greedy | ML + Scenario-aware Greedy | ML + NSGA-II |
| --- | ---: | ---: | ---: | ---: |
| Total electricity cost (USD) | 1,533.49 | 1,426.05 | 2,014.05 | 1,672.09 |
| Mean daily peak power (kW) | 56.27 | 55.38 | 58.63 | 45.30 |
| Maximum observed peak (kW) | 60.00 | 60.00 | 60.00 | 54.00 |
| Undelivered energy (kWh) | 3,182.05 | 3,074.36 | 1,691.22 | 2,842.94 |
| Energy fulfillment | 71.72% | 72.67% | 84.97% | 74.73% |
| Expected fully charged vehicles | 309.80 | 358.98 | 452.70 | 356.94 |
| Constraint violations | 0 | 0 | 0 | 0 |

Expected totals sum the daily scenario means. Mean daily peak is the mean of the 1,850 daily scenario peaks for each method.

### Recorded departure performance

| Metric | Driver-stated + Greedy | ML + Greedy | ML + Scenario-aware Greedy | ML + NSGA-II |
| --- | ---: | ---: | ---: | ---: |
| Total electricity cost (USD) | 1,563.81 | 1,455.70 | 2,052.22 | 1,740.98 |
| Mean daily peak power (kW) | 56.76 | 56.76 | 59.68 | 45.89 |
| Maximum peak (kW) | 60.00 | 60.00 | 60.00 | 54.00 |
| Undelivered energy (kWh) | 2,960.03 | 2,835.56 | 1,506.23 | 2,589.76 |
| Energy fulfillment | 73.69% | 74.80% | 86.61% | 76.98% |
| Fully charged vehicles | 346 | 380 | 479 | 370 |
| Constraint violations | 0 | 0 | 0 | 0 |

Compared with ML-greedy, the NSGA-II compromise reduced expected mean daily peak power by 18.21% and expected unmet energy by 7.53%, with a 17.25% increase in expected cost. Compared with scenario-aware greedy, it reduced expected cost by 16.98% and peak power by 22.73%, with higher expected unmet energy.

### Generated files

The full results are saved locally under `data/processed/nsga2/`.

- `charging_schedules.csv` — 2,352 vehicle-method schedules, expected outcomes and recorded charging outcomes.
- `daily_results.csv` — 148 daily comparisons of expected and recorded objectives.
- `scenario_daily_results.csv` — 7,400 daily scenario evaluations across four methods.
- `comparison.csv` — aggregate expected and recorded results for all four methods.
- `pareto_fronts.csv` — 3,654 nondominated chromosomes with their objective values, normalized scores and selection flags.
- `chromosome_order.csv` — session mapping for the genes of each daily chromosome.
- `convergence_history.csv` — initial population and 100 generations for every date (3,737 records).
- `selection_details.csv` — baseline representability, seeding, fulfillment checks and fallback decisions.
- `constraint_verification.csv` — planned and realized constraint checks for scenarios and recorded departures.

The January 21 smoke test was verified before the full evaluation. All Pareto objective vectors and selected-schedule outcomes were independently recomputed. The original Stage 4 recorded results and Stage 5 ML-greedy scenario results were reproduced, and checksums confirmed that previous experimental artifacts were preserved.

## Stage 8 — Local FastAPI coursework demo

The API reads the saved Stage 3 predictions, Stage 4 greedy schedules, Stage 5 scenarios, and Stage 6–7 comparison files from `data/processed/`. For a live request, it runs the existing daily NSGA-II optimizer with the same fitness function, seed, and selection rule, then replays the selected schedule on the 50 saved scenarios. Recorded-departure metrics are available through the saved comparison endpoint. The live endpoint uses planning data and simulated departures.

### Start the demo

From the repository root, activate your coursework virtual environment and install the API dependencies. The demo was verified on Python 3.14.5.

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn --app-dir scripts demo_api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). The OpenAPI schema is available at [`/openapi.json`](http://127.0.0.1:8000/openapi.json).

### Walkthrough for January 21, 2020

1. Expand **GET /dates**, select **Try it out**, and execute. January 21 is one of 37 test dates and has 16 eligible vehicles.
2. Expand **POST /optimize**, select **Try it out**, and execute this request.

   ```json
   {"date": "2020-01-21"}
   ```

   The live run selects Pareto schedule **#82**. The response's `expected` block reports **USD 48.62**, **44.76 kW** expected peak, **65.04 kWh** undelivered, and **78.80%** fulfillment. `constraints` reports zero violations across the 50 scenarios and a maximum realized peak of 48 kW.
3. In the `schedule` array, find station `2-39-123-23`. Its planned block runs **11:30–14:50** Los Angeles time, with **20.00 kWh** planned and **18.21 kWh** expected to be delivered. The array includes every eligible session. A session with no planned block has null start and end times.
4. Expand **GET /results**, enter `2020-01-21` in the optional `date` field, and execute. Use `expected_scenarios` to compare with the live run. `recorded_departures` shows the separate saved outcomes using actual departures. Leave `date` blank for the aggregate comparison across all 37 dates.

| January 21 expected scenarios | Cost (USD) | Peak (kW) | Undelivered (kWh) |
| --- | ---: | ---: | ---: |
| Driver-stated + Greedy | 42.74 | 57.96 | 82.88 |
| ML + Greedy | 42.52 | 55.20 | 67.43 |
| ML + Scenario-aware Greedy | 57.85 | 58.92 | 25.96 |
| ML + NSGA-II | 48.62 | 44.76 | 65.04 |

A request for `2020-01-20` returns HTTP 404 because it is outside the held-out scheduling instances.

### VS Code terminal walkthrough

Run these commands from the repository root using the local experiment files. The terminal uses the FastAPI demo's data loader and the existing scheduling modules directly. It works independently of the running API server.

```bash
source .venv/bin/activate
python -m pip install -r requirements-terminal.txt
python scripts/terminal_demo.py
```

For subsequent presentations, activate the environment and run `python scripts/terminal_demo.py`. Select a date or its menu number, or press **Enter** for January 21, 2020. Press **Enter** between the seven sections. **Ctrl+C** closes the walkthrough.

- **Saved comparisons** show Traditional Greedy, ML + Greedy and ML + NSGA-II for the selected day and for all 37 test dates. Green highlights the minimum of each objective. The scenario-aware greedy control remains in the full experiment and API.
- **Live optimization** checks the saved ML predictions against the fitted Random Forest, runs NSGA-II, and verifies the resulting plan against Stage 6. EV labels follow the original gene order even when the schedule is sorted by charging start. Gene 0 means unscheduled.
- **Charging matrix** shows all 16 half-hour slots in one panel at 108 columns or wider. Narrower windows show two consecutive panels. Full and partial green blocks indicate planned charging. Each slot reports its average and instantaneous peak power. An early departure can reduce realized power, so the planned peak can exceed the expected peak.
