# EV Charging Optimization

A Computational Intelligence coursework project that combines machine learning and a genetic algorithm to schedule workplace electric vehicle charging under uncertain departure times.

## Project idea

Several vehicles share a limited electricity supply. Each driver requests an amount of charging energy and provides an estimated departure time. The system decides when each vehicle should charge, accounting for electricity prices, station capacity and the possibility of drivers leaving earlier or later than expected.

The three optimization objectives are to:

- Minimize electricity cost.
- Minimize peak charging power.
- Minimize undelivered requested energy.

These objectives compete, so the system searches for useful trade-offs rather than assuming one timetable is best in every respect.

## How it works

1. **Prepare the data:** Clean historical Caltech charging sessions from [ACN-Data](https://ev.caltech.edu/dataset) and split dates chronologically into training, validation and test sets.
2. **Predict departures:** A Random Forest regression model uses information available at 10 a.m. and past driver history to predict remaining parking duration. ML predicts departures; it does not schedule charging.
3. **Represent uncertainty:** Combine predictions with sampled validation errors to generate 50 possible departure scenarios per day. Reuse the same scenarios throughout optimization.
4. **Optimize charging:** Integer-coded NSGA-II, implemented with **DEAP**, evolves candidate timetables using selection, crossover, mutation and capacity repair. Each vehicle's gene represents a charging start slot or an unscheduled decision.
5. **Evaluate the schedules:** Compare fixed timetables under the common scenarios and separately against recorded departures, which are excluded from schedule selection.

## Approaches compared

- **Traditional Greedy:** Uses driver-stated departures.
- **ML + Greedy:** Uses predicted departures with the same greedy rules.
- **ML + DEAP NSGA-II:** Searches complete timetables using scenario-based fitness.
- **ML + Scenario-aware Greedy:** An additional control that uses scenarios when assigning charging blocks sequentially.

## Simulation assumptions

Charging is planned from **10 a.m. to 6 p.m.**, with half-hour start slots, **6 kW per vehicle** and a **60 kW shared limit**. At most ten vehicles charge simultaneously. The vehicle count varies by day, and the full requested energy is assumed outstanding at planning time.

This is a historical simulation prototype rather than a physical charger control system.

## Terminal demonstration

With the saved dataset and experiment artifacts available, run from the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements-terminal.txt
python scripts/terminal_demo.py
```

Select a date and press **Enter** through the walkthrough to view inputs, comparisons, the optimized timetable and its chromosome. **Version 4** is the default. Add `--show-control` to display the scenario-aware Greedy comparison.
