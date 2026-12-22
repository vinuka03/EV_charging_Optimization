"""Stage 2: earliest-departure-first, tariff-aware greedy charging."""

import argparse
from pathlib import Path

import pandas as pd

from charging_simulation import (
    CHARGER_POWER_KW,
    MAX_POWER_KW,
    SCHEDULER_COLUMNS,
    ChargingInterval,
    charging_duration,
    daily_instances,
    interval_cost,
    load_sessions,
    make_slots,
    simulate_schedule,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/processed/ACN_Data_Caltech_2019_2021_cleaned.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/baseline"


def greedy_schedule(vehicles, slots):
    """Allocate contiguous intervals using only the known session requests."""
    ordered = vehicles.sort_values(["driver_stated_departure_time", "session_id"])
    reserved_power = [0.0] * len(slots)
    planning_time = slots[0].start
    horizon_end = slots[-1].end
    schedule = []

    for vehicle in ordered.itertuples(index=False):
        stated_departure = vehicle.driver_stated_departure_time
        overdue = stated_departure <= planning_time
        deadline = horizon_end if overdue else min(stated_departure, horizon_end)
        duration = charging_duration(vehicle.requested_energy_kwh)
        best_block = None
        best_key = None

        # Try each feasible slot start and extend until the request, deadline,
        # horizon or next fully occupied slot is reached.
        for index, slot in enumerate(slots):
            start = slot.start
            if start >= deadline:
                break
            if reserved_power[index] + CHARGER_POWER_KW > MAX_POWER_KW:
                continue

            target_end = min(start + duration, deadline)
            end = start
            for next_index in range(index, len(slots)):
                if reserved_power[next_index] + CHARGER_POWER_KW > MAX_POWER_KW:
                    break
                end = min(slots[next_index].end, target_end)
                if end == target_end:
                    break

            block = ChargingInterval(vehicle.session_id, start, end)
            if overdue:
                # For an already overdue vehicle, earliest feasible start wins.
                best_block = block
                break

            # Maximize feasible duration (energy); among equal durations,
            # minimize cost and then select the earlier start.
            key = (-(end - start), round(interval_cost(block, slots), 10), start)
            if best_key is None or key < best_key:
                best_key = key
                best_block = block

        if best_block is not None:
            schedule.append(best_block)
            for index, slot in enumerate(slots):
                if best_block.start < slot.end and best_block.end > slot.start:
                    reserved_power[index] += CHARGER_POWER_KW

    return schedule


def run_baseline(input_path, output_dir):
    sessions = load_sessions(input_path)
    daily_results = []
    charging_schedules = []
    example_timetable = []

    for planning_time, eligible in daily_instances(sessions):
        slots = make_slots(planning_time)

        # Isolate planning inputs from the observed future departure outcome.
        planning_vehicles = eligible[SCHEDULER_COLUMNS].copy()
        schedule = greedy_schedule(planning_vehicles, slots)
        deadlines = planning_vehicles.set_index("session_id")[
            "driver_stated_departure_time"
        ].to_dict()

        daily, vehicles, timetable = simulate_schedule(
            eligible, slots, schedule, planning_deadlines=deadlines
        )
        daily_results.append(daily)
        charging_schedules.extend(vehicles)
        if not example_timetable:
            example_timetable = timetable

    if not daily_results:
        raise ValueError("No days contain the required number of eligible vehicles.")

    daily = pd.DataFrame(daily_results)
    schedules = pd.DataFrame(charging_schedules)
    output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_dir / "daily_results.csv", index=False, float_format="%.9f")
    schedules.to_csv(output_dir / "charging_schedules.csv", index=False, float_format="%.9f")
    pd.DataFrame(example_timetable).to_csv(
        output_dir / "example_timetable.csv", index=False, float_format="%.9f"
    )

    requested = daily["requested_energy_kwh"].sum()
    delivered = daily["delivered_energy_kwh"].sum()
    vehicles = daily["eligible_vehicle_count"]
    print(f"Scheduling instances: {len(daily):,}")
    print(f"Eligible vehicle-instance records: {vehicles.sum():,}")
    print(f"Distinct sessions represented: {schedules['session_id'].nunique():,}")
    print(f"Duplicate session records: {schedules['session_id'].duplicated().sum():,}")
    print(f"Vehicles per instance (min/mean/median/max): "
          f"{vehicles.min()}/{vehicles.mean():.2f}/{vehicles.median():.0f}/{vehicles.max()}")
    print(f"Total electricity cost: USD {daily['electricity_cost_usd'].sum():,.2f}")
    print(f"Maximum daily peak power: {daily['peak_power_kw'].max():.2f} kW")
    print(f"Mean daily peak power: {daily['peak_power_kw'].mean():.2f} kW")
    print(f"Total requested energy: {requested:,.2f} kWh")
    print(f"Total delivered energy: {delivered:,.2f} kWh")
    print(f"Total undelivered energy: {daily['undelivered_energy_kwh'].sum():,.2f} kWh")
    print(f"Percentage of requested energy delivered: {100 * delivered / requested:.2f}%")
    print(f"Fully charged vehicles: {daily['fully_charged_vehicle_count'].sum():,}")
    print(f"Unscheduled vehicles: {daily['unscheduled_vehicle_count'].sum():,}")
    print(f"Overdue vehicles at planning: {daily['overdue_vehicle_count'].sum():,}")
    print(f"Constraint violations: {daily['constraint_violations'].sum():,}")
    print(f"Example timetable date: {example_timetable[0]['date']}")
    print(f"Saved results to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_baseline(args.input, args.output_dir)


if __name__ == "__main__":
    main()
