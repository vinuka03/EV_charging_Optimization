"""Stage 6: compare fixed greedy controls and DEAP NSGA-II under common uncertainty."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from charging_simulation import TIMEZONE, ChargingInterval, make_slots, simulate_schedule
from departure_scenarios import SCENARIO_COUNT, load_fixed_schedules, load_scenarios
from ml_greedy import DRIVER_METHOD, ML_METHOD, load_test_predictions
from nsga2 import (
    OBJECTIVE_TOLERANCE, ScenarioObjectives, choose_compromise,
    optimize, scenario_greedy,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data/processed"
DEFAULT_INPUT = DATA / "ACN_Data_Caltech_2019_2021_cleaned.csv"
DEFAULT_PREDICTION_DIR = DATA / "departure_prediction"
DEFAULT_SCHEDULES = DATA / "ml_greedy/charging_schedules.csv"
DEFAULT_SCENARIOS = DATA / "departure_scenarios/departure_scenarios.csv"
DEFAULT_OUTPUT = DATA / "nsga2"
SCENARIO_GREEDY = "ml_scenario_aware_greedy"
NSGA_METHOD = "ml_deap_nsga_ii"
METHOD_LABELS = {
    DRIVER_METHOD: "Traditional Greedy",
    ML_METHOD: "ML + Greedy",
    SCENARIO_GREEDY: "ML + Scenario-aware Greedy",
    NSGA_METHOD: "ML + DEAP NSGA-II",
}
METHODS = list(METHOD_LABELS)


def read_driver_schedules(schedule_path):
    frame = pd.read_csv(
        schedule_path,
        usecols=["method", "date", "session_id", "scheduled_start",
                 "scheduled_end", "planning_departure_time"],
        dtype={"date": str, "session_id": str, "method": str},
    )
    frame = frame.loc[frame["method"] == DRIVER_METHOD].copy()
    for column in ["scheduled_start", "scheduled_end", "planning_departure_time"]:
        frame[column] = pd.to_datetime(
            frame[column], format="mixed", utc=True
        ).dt.tz_convert(TIMEZONE)
    return frame


def schedule_blocks(frame):
    if not frame["scheduled_start"].isna().eq(frame["scheduled_end"].isna()).all():
        raise ValueError("A saved charging block is incomplete.")
    return [
        ChargingInterval(row.session_id, row.scheduled_start, row.scheduled_end)
        for row in frame.itertuples(index=False)
        if pd.notna(row.scheduled_start)
    ]


def scenario_matrix(scenarios, date, session_ids):
    day = scenarios.loc[scenarios["date"] == date]
    if (
        len(day) != SCENARIO_COUNT * len(session_ids)
        or set(day["session_id"]) != set(session_ids)
        or day.duplicated(["scenario_id", "session_id"]).any()
        or set(day["scenario_id"]) != set(range(1, SCENARIO_COUNT + 1))
    ):
        raise ValueError(f"Invalid common scenario roster on {date}.")
    matrix = day.pivot(
        index="scenario_id", columns="session_id", values="simulated_departure_time"
    ).loc[:, session_ids].sort_index()
    if matrix.isna().any().any():
        raise ValueError(f"Missing simulated departure on {date}.")
    return matrix


def evaluate_observations(eligible, slots, blocks, departures, deadlines):
    """Use the original simulator, including checks on realized outcomes."""
    observations = eligible.assign(actual_departure_time=list(departures))
    daily, vehicles, _ = simulate_schedule(
        observations, slots, blocks, planning_deadlines=deadlines
    )
    departure_violations = sum(
        vehicle["actual_charging_end"] is not None
        and vehicle["actual_charging_end"] > vehicle["actual_departure_time"]
        for vehicle in vehicles
    )
    energy_violations = sum(
        vehicle["delivered_energy_kwh"] > vehicle["requested_energy_kwh"] + 1e-8
        for vehicle in vehicles
    )
    daily["departure_stop_violations"] = departure_violations
    daily["realized_energy_violations"] = energy_violations
    daily["constraint_violations"] += departure_violations + energy_violations
    if daily["constraint_violations"]:
        raise RuntimeError(f"Constraint violation on {daily['date']}: {daily}")
    return daily, vehicles


def reference_scenarios(eligible, slots, blocks, matrix, deadlines=None):
    """Replay every scenario using the shared simulator for final reporting."""
    daily_rows = []
    vehicle_rows = []
    for scenario_id, departures in matrix.iterrows():
        daily, vehicles = evaluate_observations(
            eligible, slots, blocks, departures, deadlines
        )
        daily_rows.append({"scenario_id": scenario_id, **daily})
        vehicle_rows.extend(vehicles)
    daily = pd.DataFrame(daily_rows)
    expected_vehicles = pd.DataFrame(vehicle_rows).groupby("session_id").agg(
        expected_delivered_energy_kwh=("delivered_energy_kwh", "mean"),
        expected_undelivered_energy_kwh=("undelivered_energy_kwh", "mean"),
        expected_electricity_cost_usd=("electricity_cost_usd", "mean"),
        fully_charged_probability=("fully_charged", "mean"),
    )
    return daily, expected_vehicles


def expected_objectives(daily):
    return daily[["electricity_cost_usd", "peak_power_kw", "undelivered_energy_kwh"]].mean().to_numpy()


def check_vectorized(objectives, chromosome, reference):
    computed = objectives.evaluate(chromosome)[0]
    if not np.allclose(computed, expected_objectives(reference), rtol=0, atol=1e-7):
        raise RuntimeError(f"Vectorized objectives disagree with the simulator: {computed}")


def verify_smoke_candidates(objectives, eligible, slots, matrix):
    """Check three independently repaired chromosomes during the single-day test."""
    rng = np.random.default_rng(43)
    candidates = objectives.repair(rng.integers(
        0, objectives.n_slots + 1, size=(3, objectives.n_vehicles), dtype=np.int16
    ), rng)
    for chromosome in candidates:
        reference, _ = reference_scenarios(
            eligible, slots, objectives.decode(chromosome), matrix
        )
        check_vectorized(objectives, chromosome, reference)
    print("Smoke check: three additional chromosomes match the original simulator.", flush=True)


def optimize_day(date, eligible, driver_frame, saved_predictions, matrix, smoke):
    started = perf_counter()
    planning_time = saved_predictions["planning_time"].iloc[0]
    slots = make_slots(planning_time)
    session_ids = eligible["session_id"].tolist()
    objectives = ScenarioObjectives(
        session_ids, eligible["requested_energy_kwh"], slots, matrix
    )
    driver_blocks = schedule_blocks(driver_frame)
    ml_blocks = schedule_blocks(eligible)
    driver_deadlines = driver_frame.set_index("session_id")["planning_departure_time"].to_dict()
    ml_deadlines = eligible.set_index("session_id")["planning_departure_time"].to_dict()
    baseline_genes, baseline_exact = objectives.encode(ml_blocks)
    baseline_seeded = bool(baseline_exact.all() and objectives.feasible(baseline_genes).all())

    # The two saved controls are replayed exactly, even when their blocks
    # are shorter than the chromosome's required-energy duration.
    driver_reference, driver_vehicles = reference_scenarios(
        eligible, slots, driver_blocks, matrix, driver_deadlines
    )
    ml_reference, ml_vehicles = reference_scenarios(
        eligible, slots, ml_blocks, matrix, ml_deadlines
    )
    baseline_unmet = expected_objectives(ml_reference)[2]
    if baseline_seeded:
        check_vectorized(objectives, baseline_genes, ml_reference)

    predicted_order = np.argsort(
        [saved_predictions.at[session_id, "predicted_departure_time"] for session_id in session_ids],
        kind="stable",
    )
    control_genes = scenario_greedy(objectives, predicted_order)
    control_blocks = objectives.decode(control_genes)
    control_reference, control_vehicles = reference_scenarios(
        eligible, slots, control_blocks, matrix
    )
    check_vectorized(objectives, control_genes, control_reference)
    if smoke:
        verify_smoke_candidates(objectives, eligible, slots, matrix)

    seeds = [control_genes]
    if baseline_seeded:
        seeds.append(baseline_genes)
    # Reset the documented seed for each independent daily optimization.
    front_genes, front_values, history = optimize(
        objectives, seeds, baseline_unmet
    )
    chosen, scores = choose_compromise(front_values, baseline_unmet)
    if chosen is None:
        selected_blocks = ml_blocks
        selected_deadlines = ml_deadlines
        selected_reference, selected_vehicles = ml_reference, ml_vehicles
        source = "ml_baseline_fallback"
    else:
        selected_blocks = objectives.decode(front_genes[chosen])
        selected_deadlines = None
        selected_reference, selected_vehicles = reference_scenarios(
            eligible, slots, selected_blocks, matrix
        )
        check_vectorized(objectives, front_genes[chosen], selected_reference)
        source = "pareto_compromise"

    selected_unmet = expected_objectives(selected_reference)[2]
    if selected_unmet > baseline_unmet + OBJECTIVE_TOLERANCE:
        raise RuntimeError("The selected schedule violates the baseline fulfillment requirement.")
    baseline_retained = set(selected_blocks) == set(ml_blocks)
    fronts = [
        {
            "date": date,
            "pareto_id": index + 1,
            "chromosome": json.dumps(genes.tolist(), separators=(",", ":")),
            "expected_electricity_cost_usd": values[0],
            "expected_peak_power_kw": values[1],
            "expected_undelivered_energy_kwh": values[2],
            "expected_energy_fulfillment_pct": 100 * (1 - values[2] / objectives.total_requested),
            "normalized_compromise_score": scores[index],
            "meets_baseline_fulfillment": values[2] <= baseline_unmet + OBJECTIVE_TOLERANCE,
            "selected": chosen == index,
        }
        for index, (genes, values) in enumerate(zip(front_genes, front_values))
    ]
    selection = {
        "date": date,
        "eligible_vehicle_count": len(eligible),
        "ml_baseline_representable_vehicles": int(baseline_exact.sum()),
        "ml_baseline_exactly_representable": baseline_seeded,
        "ml_baseline_seed_used": baseline_seeded,
        "scenario_greedy_seed_used": True,
        "pareto_solution_count": len(front_genes),
        "fulfillment_feasible_pareto_count": sum(row["meets_baseline_fulfillment"] for row in fronts),
        "selected_pareto_id": chosen + 1 if chosen is not None else None,
        "selection_source": source,
        "baseline_retained": baseline_retained,
        "baseline_expected_undelivered_kwh": baseline_unmet,
        "selected_expected_undelivered_kwh": selected_unmet,
        "baseline_fulfillment_requirement_met": selected_unmet <= baseline_unmet + OBJECTIVE_TOLERANCE,
    }
    plans = [
        (DRIVER_METHOD, driver_blocks, driver_deadlines, driver_reference, driver_vehicles, "saved_greedy"),
        (ML_METHOD, ml_blocks, ml_deadlines, ml_reference, ml_vehicles, "saved_greedy"),
        (SCENARIO_GREEDY, control_blocks, None, control_reference, control_vehicles, "scenario_greedy"),
        (NSGA_METHOD, selected_blocks, selected_deadlines, selected_reference, selected_vehicles, source),
    ]
    print(
        f"{date}: {len(eligible)} vehicles, {len(front_genes)} Pareto schedules, "
        f"{source}, expected unmet {selected_unmet:.2f} kWh "
        f"(ML baseline {baseline_unmet:.2f}), {perf_counter() - started:.1f}s",
        flush=True,
    )
    return (eligible, slots, objectives, plans), fronts, history, selection


def summarize_daily(method, source, reference, recorded):
    requested = recorded["requested_energy_kwh"]
    return {
        "method": method, "date": recorded["date"], "selection_source": source,
        "eligible_vehicle_count": recorded["eligible_vehicle_count"],
        "requested_energy_kwh": requested,
        "expected_electricity_cost_usd": reference["electricity_cost_usd"].mean(),
        "expected_peak_power_kw": reference["peak_power_kw"].mean(),
        "maximum_scenario_peak_power_kw": reference["peak_power_kw"].max(),
        "expected_undelivered_energy_kwh": reference["undelivered_energy_kwh"].mean(),
        "expected_delivered_energy_kwh": reference["delivered_energy_kwh"].mean(),
        "expected_energy_fulfillment_pct": 100 * reference["delivered_energy_kwh"].mean() / requested,
        "expected_fully_charged_vehicles": reference["fully_charged_vehicle_count"].mean(),
        "scenario_constraint_violations": reference["constraint_violations"].sum(),
        "recorded_electricity_cost_usd": recorded["electricity_cost_usd"],
        "recorded_peak_power_kw": recorded["peak_power_kw"],
        "recorded_undelivered_energy_kwh": recorded["undelivered_energy_kwh"],
        "recorded_delivered_energy_kwh": recorded["delivered_energy_kwh"],
        "recorded_energy_fulfillment_pct": recorded["requested_energy_delivered_pct"],
        "recorded_fully_charged_vehicles": recorded["fully_charged_vehicle_count"],
        "recorded_constraint_violations": recorded["constraint_violations"],
    }


def summarize_comparison(daily_results):
    rows = []
    for method in METHODS:
        days = daily_results.loc[daily_results["method"] == method]
        requested = days["requested_energy_kwh"].sum()
        for evaluation in ["expected", "recorded"]:
            delivered = days[f"{evaluation}_delivered_energy_kwh"].sum()
            rows.append({
                "method": method, "evaluation": evaluation,
                "scheduling_instances": len(days),
                "eligible_vehicle_count": days["eligible_vehicle_count"].sum(),
                "requested_energy_kwh": requested,
                "total_electricity_cost_usd": days[f"{evaluation}_electricity_cost_usd"].sum(),
                "mean_daily_peak_power_kw": days[f"{evaluation}_peak_power_kw"].mean(),
                "maximum_peak_power_kw": days[
                    "maximum_scenario_peak_power_kw" if evaluation == "expected" else "recorded_peak_power_kw"
                ].max(),
                "total_undelivered_energy_kwh": days[f"{evaluation}_undelivered_energy_kwh"].sum(),
                "delivered_energy_kwh": delivered,
                "energy_fulfillment_pct": 100 * delivered / requested,
                "fully_charged_vehicles": days[f"{evaluation}_fully_charged_vehicles"].sum(),
                "constraint_violations": days[
                    "scenario_constraint_violations" if evaluation == "expected" else "recorded_constraint_violations"
                ].sum(),
            })
    return pd.DataFrame(rows)


def constraint_record(method, evaluation, results):
    return {
        "method": method, "evaluation": evaluation, "date": results["date"].iloc[0],
        "evaluations": len(results),
        "maximum_planned_peak_kw": results["planned_peak_power_kw"].max(),
        "maximum_realized_peak_kw": results["peak_power_kw"].max(),
        **{column: results[column].sum() for column in results if column.endswith("violations")},
    }


def run_evaluation(input_path, prediction_dir, schedule_path, scenario_path, output_dir, date_filter):
    predictions = load_test_predictions(prediction_dir)
    ml = load_fixed_schedules(schedule_path, predictions)
    driver = read_driver_schedules(schedule_path)
    scenarios = load_scenarios(scenario_path)
    if set(scenarios["date"]) != set(predictions["date"]):
        raise ValueError("The persisted scenario dates differ from the test split.")
    if (
        len(driver) != len(predictions)
        or set(zip(driver["date"], driver["session_id"]))
        != set(zip(predictions["date"], predictions.index))
    ):
        raise ValueError("The saved driver-stated schedules differ from the test roster.")
    if date_filter and date_filter not in set(predictions["date"]):
        raise ValueError("The requested smoke-test date is outside the held-out test split.")

    optimized_days = []
    pareto_rows, history_rows, selection_rows, order_rows = [], [], [], []
    for date, eligible in ml.groupby("date", sort=True):
        if date_filter and date != date_filter:
            continue
        eligible = eligible.sort_values("session_id").reset_index(drop=True)
        session_ids = eligible["session_id"].tolist()
        saved = predictions.loc[predictions["date"] == date]
        matrix = scenario_matrix(scenarios, date, session_ids)
        driver_frame = driver.loc[driver["date"] == date]
        day, fronts, history, selection = optimize_day(
            date, eligible, driver_frame, saved, matrix, bool(date_filter)
        )
        optimized_days.append(day)
        pareto_rows.extend(fronts)
        history_rows.extend({"date": date, **row} for row in history)
        selection_rows.append(selection)
        order_rows.extend(
            {"date": date, "gene_index": index + 1, "session_id": session_id}
            for index, session_id in enumerate(session_ids)
        )

    # No recorded test departure is read before every schedule is selected.
    recorded_departures = pd.read_csv(
        input_path, usecols=["session_id", "actual_departure_time"],
        dtype={"session_id": str},
    ).set_index("session_id")["actual_departure_time"]
    recorded_departures = pd.to_datetime(recorded_departures, utc=True).dt.tz_convert(TIMEZONE)

    daily_rows, scenario_rows, vehicle_frames, constraint_rows = [], [], [], []
    for eligible, slots, objectives, plans in optimized_days:
        recorded_times = eligible["session_id"].map(recorded_departures)
        if recorded_times.isna().any():
            raise ValueError("A fixed schedule is missing its recorded departure.")
        for method, blocks, deadlines, reference, expected_vehicles, source in plans:
            recorded, vehicles = evaluate_observations(
                eligible, slots, blocks, recorded_times, deadlines
            )
            daily_rows.append(summarize_daily(method, source, reference, recorded))
            scenario_rows.append(reference.assign(method=method))
            constraint_rows.append(constraint_record(method, "scenarios", reference))
            constraint_rows.append(constraint_record(method, "recorded", pd.DataFrame([recorded])))
            genes, exact = objectives.encode(blocks)
            metadata = pd.DataFrame({
                "session_id": objectives.session_ids,
                "start_slot_gene": genes,
                "chromosome_exactly_representable": exact,
            })
            frame = pd.DataFrame(vehicles).merge(
                metadata, on="session_id", validate="one_to_one"
            ).merge(expected_vehicles.reset_index(), on="session_id", validate="one_to_one")
            frame.insert(0, "method", method)
            frame.insert(1, "selection_source", source)
            vehicle_frames.append(frame)

    daily = pd.DataFrame(daily_rows)
    comparison = summarize_comparison(daily)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "charging_schedules.csv": pd.concat(vehicle_frames, ignore_index=True),
        "daily_results.csv": daily,
        "scenario_daily_results.csv": pd.concat(scenario_rows, ignore_index=True),
        "comparison.csv": comparison,
        "pareto_fronts.csv": pd.DataFrame(pareto_rows),
        "convergence_history.csv": pd.DataFrame(history_rows),
        "constraint_verification.csv": pd.DataFrame(constraint_rows),
        "selection_details.csv": pd.DataFrame(selection_rows),
        "chromosome_order.csv": pd.DataFrame(order_rows),
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False, float_format="%.10f")
    selection_frame = outputs["selection_details.csv"]
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Exactly representable ML baseline dates: {selection_frame['ml_baseline_seed_used'].sum()}")
    print(f"ML baseline retained on {selection_frame['baseline_retained'].sum()} dates.")
    print(f"Saved {len(outputs)} CSV files to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    parser.add_argument("--schedules", type=Path, default=DEFAULT_SCHEDULES)
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--date", help="Run the single-day smoke test (YYYY-MM-DD).")
    args = parser.parse_args()
    output = args.output_dir or (DEFAULT_OUTPUT / "smoke_test" if args.date else DEFAULT_OUTPUT)
    run_evaluation(args.input, args.prediction_dir, args.schedules, args.scenarios, output, args.date)


if __name__ == "__main__":
    main()
