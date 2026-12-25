# Multi-Objective Electric Vehicle Charging Scheduling Under Uncertainty Using Machine Learning and Genetic Algorithms

This Computational Intelligence coursework project investigates EV charging scheduling to minimize electricity cost, peak power demand, and undelivered charging energy.

The [seven-section terminal demo](#stage-8--rich-terminal-coursework-demonstration) and analysis default to **Version 4**. With the saved files and dependencies installed, run `python scripts/terminal_demo.py`. Use `--version original` to replay the first Random Forest with DEAP. Stages 3–6 below document the original experiments, with the Version 4 changes described separately.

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

## Stage 3 — Original ML departure-time prediction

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

### Separate Version 4 experiment

Run from the repository root using the cleaned Stage 1 dataset, the saved Stage 3 split assignments, fitted model and predictions, and the Stage 4 greedy comparison. Use the same environment as the terminal demo.

```bash
python -m pip install -r requirements-terminal.txt
python -B scripts/departure_prediction_v4.py
```

The default destination is `data/processed/departure_prediction_v4/`. Each run requires a new directory. For a repeat run, use `python -B scripts/departure_prediction_v4.py --output-dir data/processed/departure_prediction_v4_repeat`. The demo loads this model and the frozen history by default.

Version 4 clones the original pipeline and sets the forest criterion to `absolute_error`. It keeps 200 trees, unlimited depth, a minimum of 10 samples per leaf, one worker and seed 42. Its extra inputs are the driver's median remaining minutes from 10 a.m., completed visit count and fraction of visits ending by noon.

For each training date, only training visits completed strictly before 10 a.m. Los Angeles time contribute to history. A first visit gets a count of zero and the pooled median and noon fraction from those completed visits. All three values start at zero when no visits have finished. Validation and test both use the same frozen training history. Unseen drivers get zero visits, 436.36 minutes and a 6.99% noon rate. The driver-median baseline uses the same median fallback.

The script checks the original date assignments and stops before loading test sessions unless validation MAE rounds to 94.13 minutes. It checks the original forest's predictions against Stage 3 and its greedy totals against Stage 4. All three greedy runs use identical charging rules and recorded departures for simulation.

- `random_forest_model.joblib`, `driver_history.csv` and `fallback.csv` together support inference. Load driver IDs as strings to keep leading zeros. Pass the history table indexed by user ID and the fallback dictionary to `features` as a pair.
- `predictions.csv` contains validation and test estimates for all five methods. `validation_residuals.csv` contains actual minus predicted minutes for Version 4 on validation only.
- `evaluation_results.csv` reports error metrics and inclusive time windows by split. Returning and unseen status refer to training membership. Departures by noon include sessions ending exactly at noon.
- `greedy_daily_results.csv` and `greedy_comparison.csv` contain daily outcomes and the 37-date comparison. Fulfillment divides total delivered energy by total requested energy.

## Stage 4 — Original ML and Greedy scheduling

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

## Stage 5 — Original departure scenarios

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

## Stage 6 — Original DEAP NSGA-II experiment

The optimizer compares four methods on the same 37 test dates and 588 sessions. Each method uses the same 50 saved departure scenarios per day. The code reads the planning-time ML forecasts, controls and departure draws from Stages 3–5. Schedule selection finishes for all dates before the recorded departure column is loaded for final evaluation.

### Reproduce the experiment

Use Python 3.14.5 and the saved coursework files in `data/processed/`. From the repository root, install the pinned dependencies. The evaluation loads the saved predictions and departures. The terminal also checks the saved predictions against the fitted model.

```bash
python3 -m venv .venv  # first setup only
source .venv/bin/activate
python -m pip install -r requirements-terminal.txt
python -m pip check
python scripts/optimize_charging.py --date 2020-01-21 --output-dir data/processed/nsga2_deap_smoke
python scripts/optimize_charging.py
python scripts/analyze_results.py --version original
```

For a demo with the verified results already available, skip these experiment runs and follow the terminal walkthrough below. The local archives `data/processed/nsga2_numpy_original/` and `data/processed/results_analysis_numpy_original/` preserve the earlier NumPy optimizer and analysis outputs. The current results use the method key `ml_deap_nsga_ii`. Generated data and the archives are excluded from Git.

### Integer representation and physical model

Each vehicle has one gene, in ascending session-ID order. Start values 1–16 represent 10:00 through 17:30 in half-hour steps. Gene 0 leaves the vehicle unscheduled. Scheduled duration is requested energy divided by 6 kW, capped at 18:00. A partial final slot is allowed. The station can operate at most ten 6 kW chargers simultaneously. Each fixed block stops when the simulated vehicle leaves. The tariff is USD 0.10/kWh from 12:00 to 15:00 and USD 0.30/kWh otherwise in the planning window.

The ML + Scenario-aware Greedy control orders vehicles by predicted departure, breaking ties by session ID. It chooses the capacity-feasible start with greatest expected energy, then lowest expected cost, then earliest start. It seeds every daily population. The saved ML + Greedy plan is also seeded when every block can be encoded exactly and respects capacity. A start-only gene cannot directly reproduce a greedy block truncated early by a deadline or capacity. Across the test set, 517 of 588 blocks and 6 full daily schedules qualified.

### How the DEAP optimizer works

The optimizer in [scripts/nsga2.py](scripts/nsga2.py) uses DEAP 1.4.4. Each independent day starts with 100 individuals and runs for 100 generations. Python's random generator drives the DEAP operators and NumPy's generator drives the original repair routine. Both are initialized with seed 42 per day.

| Operation | Implementation | Coursework interpretation |
| --- | --- | --- |
| Fitness definition | `creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0, -1.0))` | Minimize all three objectives. |
| Integer chromosome and population | `creator.Individual`, `base.Toolbox`, `tools.initRepeat`, `random.randint` | Create one list per vehicle batch with one integer per EV in 0–16. Insert the feasible greedy seeds. |
| Capacity repair | `ScenarioObjectives.repair` in `repair_and_evaluate` | Visit vehicles in shuffled order. Move a conflicting start to the closest feasible start or use 0 when necessary. |
| Fitness evaluation and assignment | `toolbox.evaluate` calls `ScenarioObjectives.evaluate`. Each DEAP individual receives its own `fitness.values`. | NumPy batches the tariff, simultaneous power and energy calculations over all 50 departures per vehicle. The vector is expected cost in USD, mean scenario peak in kW and expected unmet energy in kWh. |
| Parent selection | `tools.selTournamentDCD` | Compare dominance, then crowding distance, then break ties randomly. |
| Variation | `algorithms.varAnd`, `tools.cxUniform` and `tools.mutUniformInt` | Each pair crosses with probability 0.90 and each gene has a 0.50 swap probability during crossover. Every child receives a mutation trial with probability 1/n per gene for n vehicles. A uniform integer redraw can repeat the original value. |
| NSGA-II survival | `tools.selNSGA2` | Rank the combined 100 parents and 100 children using DEAP's nondominated sorting and crowding distance. Keep 100 survivors. The first call sets crowding distances before tournament selection. |
| Front reporting | `tools.sortLogNondominated` | Extract the first front each generation and remove duplicate chromosomes for final export. |

Min-max normalization and equal weights are applied across the entire final front. The resulting scores are filtered by the ML + Greedy daily fulfillment requirement (expected undelivered energy at or below the daily ML baseline, allowing 1e-7 kWh for numerical precision). The lowest eligible score wins. Ties favor lower unmet energy, lower cost, lower peak, then original front order. If none qualifies, the original ML-greedy schedule is retained. The DEAP experiment met the requirement on all 37 dates without retaining any baseline schedule.

### Four-method comparison

The totals cover 37 dates and 588 sessions. Cost and undelivered energy are summed over dates. Daily peak power is measured instantaneously, then averaged over the 50 scenarios for each date in the expected evaluation. The recorded evaluation uses one observed outcome per date.

#### Expected scenario performance

| Metric | Traditional Greedy | ML + Greedy | ML + Scenario-aware Greedy | ML + DEAP NSGA-II |
| --- | ---: | ---: | ---: | ---: |
| Total cost (USD) | 1,533.49 | 1,426.05 | 2,014.05 | 1,686.82 |
| Mean daily peak (kW) | 56.27 | 55.38 | 58.63 | 44.34 |
| Maximum peak (kW) | 60.00 | 60.00 | 60.00 | 60.00 |
| Total undelivered energy (kWh) | 3,182.05 | 3,074.36 | 1,691.22 | 2,875.61 |
| Energy fulfillment (%) | 71.72 | 72.67 | 84.97 | 74.44 |
| Fully charged vehicles | 309.80 | 358.98 | 452.70 | 352.80 |
| Constraint violations | 0 | 0 | 0 | 0 |

#### Recorded departure performance

| Metric | Traditional Greedy | ML + Greedy | ML + Scenario-aware Greedy | ML + DEAP NSGA-II |
| --- | ---: | ---: | ---: | ---: |
| Total cost (USD) | 1,563.81 | 1,455.70 | 2,052.22 | 1,750.40 |
| Mean daily peak (kW) | 56.76 | 56.76 | 59.68 | 44.76 |
| Maximum peak (kW) | 60.00 | 60.00 | 60.00 | 60.00 |
| Total undelivered energy (kWh) | 2,960.03 | 2,835.56 | 1,506.23 | 2,597.08 |
| Energy fulfillment (%) | 73.69 | 74.80 | 86.61 | 76.92 |
| Fully charged vehicles | 346 | 380 | 479 | 371 |
| Constraint violations | 0 | 0 | 0 | 0 |

### Migration from the archived NumPy experiment

The controls, scenarios, physical model and selection rule were fixed. DEAP uses different random draws, mating tournaments, mutation resets and crowding-based survival. These differences can change the Pareto population and the chosen compromise at the same seed. The historical results are reported separately from the four current methods.

| Evaluation | Optimizer | Total cost (USD) | Mean daily peak (kW) | Maximum peak (kW) | Undelivered (kWh) | Fulfillment |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Expected | Original NumPy | 1,672.09 | 45.30 | 54.00 | 2,842.94 | 74.73% |
| Expected | DEAP | 1,686.82 | 44.34 | 60.00 | 2,875.61 | 74.44% |
| Recorded | Original NumPy | 1,740.98 | 45.89 | 54.00 | 2,589.76 | 76.98% |
| Recorded | DEAP | 1,750.40 | 44.76 | 60.00 | 2,597.08 | 76.92% |

DEAP lowered the mean daily peak in both evaluations. Total cost, the maximum observed peak and undelivered energy increased relative to the archived optimizer. The comparison uses one random seed, so the differences describe this run and cannot establish a general advantage for either implementation.

### Verification and files

The January 21 smoke test ran before the full 37-day experiment. Runtime tracing verified DEAP's initialization, tournament, crossover, mutation, variation and survival calls. The first-day run matched its repeat in the full evaluation. All three objectives for each selected DEAP plan were replayed using the shared simulator across 50 saved departures. All four methods had zero violations in 7,400 scenario and 148 recorded daily evaluations.

The full experiment exports 3,647 unique daily Pareto chromosomes across 37 fronts in `data/processed/nsga2/`. The nine CSV files are:

- `charging_schedules.csv` — 2,352 vehicle and method allocations with expected and recorded outcomes.
- `daily_results.csv`, `scenario_daily_results.csv`, and `comparison.csv` — daily, per-scenario and aggregate measures.
- `pareto_fronts.csv` and `chromosome_order.csv` — nondominated chromosomes and the session corresponding to each gene.
- `convergence_history.csv` — generation 0 through 100 on each date.
- `selection_details.csv` — exact seed eligibility, threshold, Pareto ID and retention checks.
- `constraint_verification.csv` — planned and realized feasibility across scenarios and recorded departures.

### Version 4 scheduling results

The Version 4 experiment uses the same 37 dates, 588 sessions and 50 scenarios per date. Each draw keeps the original validation session ID. Its Version 4 residual is added to the Version 4 prediction, with 387 of 29,400 durations clipped to zero. Expected results use each experiment's own departure distribution. Recorded results replay fixed schedules against the same observed departures.

The demo reads the fitted pipeline and frozen history from `data/processed/departure_prediction_v4/`. Planning predictions, fixed controls and scenarios come from `data/processed/uncertainty_v4/`. The matching DEAP schedules, daily outcomes, fronts, selections, convergence history and comparison are in its `nsga2/` subdirectory. The original mode reads `departure_prediction/`, `ml_greedy/`, `departure_scenarios/` and `nsga2/` directly under `data/processed/`.

The daily Version 4 ML + Greedy schedule sets the minimum expected fulfillment for the DEAP compromise. The start-slot encoding reproduced 493 of 588 greedy blocks and three entire dates. A Pareto solution qualified on all 37 days. The experiment used seed 42 throughout.

| Version 4 evaluation | Method | Cost (USD) | Mean daily peak (kW) | Undelivered (kWh) | Fulfillment |
| --- | --- | ---: | ---: | ---: | ---: |
| Expected | Traditional Greedy | 1,561.53 | 57.30 | 2,963.02 | 73.66% |
| Expected | ML + Greedy | 1,467.60 | 57.07 | 2,782.22 | 75.27% |
| Expected | ML + Scenario-aware Greedy | 2,045.36 | 58.96 | 1,469.98 | 86.93% |
| Expected | ML + DEAP NSGA-II | 1,753.53 | 45.84 | 2,526.43 | 77.54% |
| Recorded | Traditional Greedy | 1,563.81 | 56.76 | 2,960.03 | 73.69% |
| Recorded | ML + Greedy | 1,492.47 | 56.76 | 2,688.20 | 76.11% |
| Recorded | ML + Scenario-aware Greedy | 2,066.85 | 59.51 | 1,427.62 | 87.31% |
| Recorded | ML + DEAP NSGA-II | 1,786.61 | 45.41 | 2,455.60 | 78.17% |

Against Version 4 ML + Greedy, DEAP lowered the recorded mean daily peak by 11.35 kW and delivered 232.61 kWh more for an additional USD 294.14. The scenario-aware control delivered the most energy and had the highest cost and mean daily peak. All four methods had zero violations.

## Stage 7 — Analysis and coursework figures

Run these commands in the demo environment. The analyzer reads saved results and checks both the daily and aggregate objectives. It exports 300 DPI PNGs, vector PDFs, comparison tables, paired differences and a [Version 4 summary](data/processed/uncertainty_v4/results_analysis/summary.md).

```bash
python scripts/analyze_results.py
python scripts/analyze_results.py --version original
python scripts/analyze_results.py --version original --output-dir data/processed/original_analysis_copy
```

The first command builds the Version 4 report in `data/processed/uncertainty_v4/results_analysis/`. The second verifies the original results in read-only mode. The third writes a separate original report. The archived figures remain in `data/processed/results_analysis/`. The original optimizer migration table compares the earlier NumPy and DEAP implementations.

| Figure | File stem |
| --- | --- |
| Expected performance under uncertainty | `expected_performance` |
| Performance using recorded departures | `recorded_performance` |
| January 21 Pareto front and selected schedule | `pareto_2020-01-21` |
| January 21 convergence, independent minima and qualified compromise | `convergence_2020-01-21` |

The comparison figures focus on the three primary coursework methods. The analysis tables retain the scenario-aware control. Each comparison figure shows total cost, mean daily peak and total undelivered energy for the same cohort.

## Stage 8 — Rich terminal coursework demonstration

Run the following commands from the repository root, with the experiment files present. A 108-column or wider VS Code terminal shows the entire timetable in one panel.

```bash
source .venv/bin/activate
python -m pip install -r requirements-terminal.txt
python scripts/terminal_demo.py
python scripts/terminal_demo.py --show-control
python scripts/terminal_demo.py --version original
python scripts/terminal_demo.py --version original --show-control
```

Version 4 is the default and can also be selected with `--version v4`. The optional `--show-control` column adds ML + Scenario-aware Greedy to Sections 3 and 7. This control uses the same departure scenarios as DEAP, so you can discuss how schedule optimization affects the results when uncertainty information is shared. The demo checks the fitted pipeline, driver history where applicable, forecast values, sampled residuals, fixed blocks, selected Pareto objectives and comparison totals for the chosen version. Only the selected date runs live.

Press **Enter** for January 21, 2020, or type another listed date or menu number. Press **Enter** between sections and **Ctrl+C** to exit.

January 21 has 16 EVs. The Version 4 selection file identifies **#77** among 97 Pareto solutions. Of these, 19 met the ML + Greedy fulfillment threshold. The verified live schedule has USD 45.80 expected cost, 49.80 kW expected peak, 66.92 kWh expected undelivered energy and 78.19% expected fulfillment, with zero violations. Original mode reproduces **#91** among 99 alternatives. Each run reads the saved ID from its own selection file and checks the chromosome, individual charging blocks and expected objectives.

Section 2 separates the selected day's planning inputs from the **SAVED** prediction evaluation across all 588 test sessions.

| Departure estimate | MAE (min) | Within 60 minutes |
| --- | ---: | ---: |
| Version 4 Random Forest | 109.50 | 53.23% |
| Driver-stated departure | 216.12 | 26.87% |
| Driver-specific median | 105.62 | 56.97% |

MAE averages absolute departure errors. The percentage counts estimates at most 60 minutes from recorded departure. **Energy fulfillment** measures the percentage of requested kWh that charging delivered. The original RF achieved 125.31 minutes and 47.11% within 60 minutes. Its evaluation stores MAE, and the demo calculates the 60-minute percentage from its saved test predictions. Only Version 4 has a saved driver-specific median evaluation.

1. **Scheduling instance** shows the morning roster, tariffs, power limits and uncertainty sample size.
2. **Vehicle inputs** checks the fitted Random Forest against the saved predictions. All local times use Los Angeles time.
3. **Daily comparison** shows saved expected and recorded objectives for Traditional Greedy, ML + Greedy and ML + DEAP NSGA-II.
4. **Live timetable** runs the same DEAP optimizer and scenario simulator and checks the chosen allocation against the saved DEAP experiment.
5. **Charging matrix** shows full and partial charging, average and instantaneous peak station power, and the 60 kW limit.
6. **Optimization summary** shows the chromosome, population, generation count, Pareto selection, constraints and objective changes relative to ML + Greedy.
7. **Overall results** shows the saved expected and recorded comparisons across all 37 dates and 588 sessions for the active version.

EV numbers follow chromosome order throughout the walkthrough. The timetable is sorted by start time, and a zero gene identifies an unscheduled vehicle. Recorded outcomes appear in the comparison tables after the original experiment's schedule selection.
