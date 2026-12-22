"""Shared daily EV charging instances, tariffs, and outcome simulation."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time

import pandas as pd


TIMEZONE = "America/Los_Angeles"
PLANNING_HOUR = 10
HORIZON_HOURS = 8
SLOT_MINUTES = 30
CHARGER_POWER_KW = 6.0
MAX_POWER_KW = 60.0
MIN_VEHICLES = 10
ENERGY_TOLERANCE = 1e-8

SCHEDULER_COLUMNS = [
    "session_id", "driver_stated_departure_time", "requested_energy_kwh"
]
TIMESTAMP_COLUMNS = [
    "connection_time", "actual_departure_time",
    "driver_stated_departure_time", "user_input_timestamp",
]


@dataclass(frozen=True)
class TimeSlot:
    start: pd.Timestamp
    end: pd.Timestamp
    tariff: float


@dataclass(frozen=True)
class ChargingInterval:
    """A continuous interval at the fixed charger power."""

    session_id: str
    start: pd.Timestamp
    end: pd.Timestamp


def load_sessions(csv_path):
    sessions = pd.read_csv(
        csv_path,
        usecols=[*SCHEDULER_COLUMNS, "station_id", "connection_time",
                 "actual_departure_time", "user_input_timestamp"],
        dtype={"session_id": str, "station_id": str},
    )
    for column in TIMESTAMP_COLUMNS:
        sessions[column] = pd.to_datetime(
            sessions[column], utc=True
        ).dt.tz_convert(TIMEZONE)
    return sessions


def daily_instances(sessions):
    """Reconstruct each morning batch using only that day's arrivals."""
    if sessions["session_id"].isna().any() or sessions["session_id"].duplicated().any():
        raise ValueError("Daily scheduling requires unique, non-missing session IDs.")

    connection_days = sessions["connection_time"].dt.tz_convert(TIMEZONE).dt.normalize()
    for day, day_sessions in sessions.groupby(connection_days, sort=True):
        planning_time = pd.Timestamp(
            datetime.combine(day.date(), time(PLANNING_HOUR)), tz=TIMEZONE
        )
        eligible = day_sessions.loc[
            (day_sessions["connection_time"] <= planning_time)
            & (day_sessions["actual_departure_time"] > planning_time)
            & (day_sessions["user_input_timestamp"] <= planning_time)
        ]
        if len(eligible) >= MIN_VEHICLES:
            yield planning_time, eligible.copy()


def make_slots(planning_time):
    """Build the 16 half-hour slots with their illustrative tariffs."""
    duration = pd.Timedelta(minutes=SLOT_MINUTES)
    slots = []
    for index in range(HORIZON_HOURS * 60 // SLOT_MINUTES):
        start = planning_time + index * duration
        tariff = 0.10 if 12 <= start.hour < 15 else 0.30
        slots.append(TimeSlot(start, start + duration, tariff))
    return slots


def charging_duration(energy_kwh):
    # Use integral microseconds to avoid floating-point drift at slot boundaries.
    microseconds = round(energy_kwh / CHARGER_POWER_KW * 3_600_000_000)
    return pd.Timedelta(microseconds=microseconds)


def interval_energy(start, end):
    return max(0.0, (end - start).total_seconds() / 3600) * CHARGER_POWER_KW


def interval_cost(interval, slots):
    return sum(
        interval_energy(
            max(interval.start, slot.start), min(interval.end, slot.end)
        ) * slot.tariff
        for slot in slots
    )


def summarize_slot(intervals, slot):
    """Measure the instantaneous peak and energy within one time slot."""
    events = defaultdict(int)
    energy = 0.0
    active_sessions = set()
    for interval in intervals:
        start = max(interval.start, slot.start)
        end = min(interval.end, slot.end)
        if start < end:
            events[start] += 1
            events[end] -= 1
            energy += interval_energy(start, end)
            active_sessions.add(interval.session_id)

    active = peak = 0
    for _, change in sorted(events.items()):
        active += change
        peak = max(peak, active)

    return energy, peak * CHARGER_POWER_KW, sorted(active_sessions)


def simulate_schedule(eligible, slots, schedule, planning_deadlines=None):
    """Evaluate a fixed schedule against actual departures without rescheduling.

    A schedule can contain multiple intervals for a session, so later methods
    can use the same evaluator. Each interval charges at 6 kW. A method
    may supply its own departure deadlines for planning-constraint checks.
    """
    planning_time = slots[0].start
    horizon_end = slots[-1].end
    date = planning_time.date().isoformat()
    slot_starts = {slot.start for slot in slots}
    eligible_ids = set(eligible["session_id"])
    by_session = defaultdict(list)
    planned_intervals = []
    actual_intervals = []
    violations = {
        "ineligible_session_violations": 0,
        "invalid_interval_violations": 0,
        "horizon_violations": 0,
        "slot_alignment_violations": 0,
        "planning_deadline_violations": 0,
        "vehicle_overlap_violations": 0,
        "requested_energy_violations": 0,
        "planned_capacity_violations": 0,
        "actual_capacity_violations": 0,
    }

    for interval in schedule:
        if interval.session_id not in eligible_ids:
            violations["ineligible_session_violations"] += 1
            continue
        if interval.end <= interval.start:
            violations["invalid_interval_violations"] += 1
            continue
        if interval.start < planning_time or interval.end > horizon_end:
            violations["horizon_violations"] += 1
        if interval.start not in slot_starts:
            violations["slot_alignment_violations"] += 1
        by_session[interval.session_id].append(interval)
        planned_intervals.append(interval)

    vehicle_results = []
    for vehicle in eligible.itertuples(index=False):
        requested = vehicle.requested_energy_kwh
        stated_departure = vehicle.driver_stated_departure_time
        overdue = stated_departure <= planning_time
        deadline = (
            planning_deadlines.get(vehicle.session_id)
            if planning_deadlines is not None else None
        )
        planned = sorted(by_session[vehicle.session_id], key=lambda block: block.start)
        planned_energy = sum(interval_energy(block.start, block.end) for block in planned)
        if planned_energy > requested + ENERGY_TOLERANCE:
            violations["requested_energy_violations"] += 1

        previous_end = planning_time
        remaining = requested
        realized = []
        for block in planned:
            if block.start < previous_end:
                violations["vehicle_overlap_violations"] += 1
            if deadline is not None and planning_time < deadline < block.end:
                violations["planning_deadline_violations"] += 1

            # Intersect with the observation window and the actual time parked.
            # Any slot lost to departure stays unused for this fixed schedule.
            start = max(block.start, previous_end, planning_time)
            end = min(
                block.end, vehicle.actual_departure_time, horizon_end,
                start + charging_duration(remaining),
            )
            if start < end:
                interval = ChargingInterval(vehicle.session_id, start, end)
                realized.append(interval)
                remaining = max(0.0, remaining - interval_energy(start, end))
            previous_end = max(previous_end, block.end)

        actual_intervals.extend(realized)
        delivered = requested - remaining
        vehicle_results.append({
            "date": date,
            "session_id": vehicle.session_id,
            "station_id": vehicle.station_id,
            "connection_time": vehicle.connection_time,
            "user_input_timestamp": vehicle.user_input_timestamp,
            "driver_stated_departure_time": stated_departure,
            "actual_departure_time": vehicle.actual_departure_time,
            "overdue_at_planning": overdue,
            "requested_energy_kwh": requested,
            "required_charging_minutes": requested / CHARGER_POWER_KW * 60,
            "scheduled_start": planned[0].start if planned else None,
            "scheduled_end": max(block.end for block in planned) if planned else None,
            "planned_charging_minutes": planned_energy / CHARGER_POWER_KW * 60,
            "planned_energy_kwh": planned_energy,
            "planned_cost_usd": sum(interval_cost(block, slots) for block in planned),
            "actual_charging_start": realized[0].start if realized else None,
            "actual_charging_end": realized[-1].end if realized else None,
            "actual_charging_minutes": delivered / CHARGER_POWER_KW * 60,
            "delivered_energy_kwh": delivered,
            "undelivered_energy_kwh": remaining,
            "electricity_cost_usd": sum(interval_cost(block, slots) for block in realized),
            "fully_charged": remaining <= ENERGY_TOLERANCE,
        })

    slot_results = []
    for slot in slots:
        planned_energy, planned_peak, planned_ids = summarize_slot(planned_intervals, slot)
        actual_energy, actual_peak, actual_ids = summarize_slot(actual_intervals, slot)
        if planned_peak > MAX_POWER_KW:
            violations["planned_capacity_violations"] += 1
        if actual_peak > MAX_POWER_KW:
            violations["actual_capacity_violations"] += 1
        slot_results.append({
            "date": date,
            "slot_start": slot.start,
            "slot_end": slot.end,
            "tariff_usd_per_kwh": slot.tariff,
            "planned_vehicle_count": len(planned_ids),
            "actual_vehicle_count": len(actual_ids),
            "planned_peak_power_kw": planned_peak,
            "actual_peak_power_kw": actual_peak,
            "planned_energy_kwh": planned_energy,
            "delivered_energy_kwh": actual_energy,
            "electricity_cost_usd": actual_energy * slot.tariff,
            "planned_session_ids": " | ".join(planned_ids),
            "actual_session_ids": " | ".join(actual_ids),
        })

    requested = sum(row["requested_energy_kwh"] for row in vehicle_results)
    delivered = sum(row["delivered_energy_kwh"] for row in vehicle_results)
    scheduled = sum(row["scheduled_start"] is not None for row in vehicle_results)
    daily_result = {
        "date": date,
        "planning_start": planning_time,
        "planning_end": horizon_end,
        "eligible_vehicle_count": len(eligible),
        "overdue_vehicle_count": sum(row["overdue_at_planning"] for row in vehicle_results),
        "scheduled_vehicle_count": scheduled,
        "unscheduled_vehicle_count": len(eligible) - scheduled,
        "fully_charged_vehicle_count": sum(row["fully_charged"] for row in vehicle_results),
        "requested_energy_kwh": requested,
        "planned_energy_kwh": sum(row["planned_energy_kwh"] for row in vehicle_results),
        "delivered_energy_kwh": delivered,
        "undelivered_energy_kwh": sum(row["undelivered_energy_kwh"] for row in vehicle_results),
        "requested_energy_delivered_pct": 100 * delivered / requested,
        "electricity_cost_usd": sum(row["electricity_cost_usd"] for row in slot_results),
        "peak_power_kw": max(row["actual_peak_power_kw"] for row in slot_results),
        "planned_peak_power_kw": max(row["planned_peak_power_kw"] for row in slot_results),
        **violations,
        "constraint_violations": sum(violations.values()),
    }
    return daily_result, vehicle_results, slot_results
