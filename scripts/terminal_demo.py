"""Interactive Rich presentation of the saved experiments and a live DEAP NSGA-II run."""

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from itertools import groupby
import json
import sys

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from charging_simulation import (
    CHARGER_POWER_KW, MAX_POWER_KW, SLOT_MINUTES, TIMEZONE, ChargingInterval, TimeSlot,
    charging_duration, interval_energy, make_slots, summarize_slot,
)
from demo_data import DemoData, EXPERIMENTS, load_demo_data
from ml_greedy import DRIVER_METHOD, ML_METHOD
from nsga2 import GENERATIONS, MAX_ACTIVE, OBJECTIVE_TOLERANCE, POPULATION_SIZE, RANDOM_SEED
from optimize_charging import (
    SCENARIO_GREEDY, METHOD_LABELS, NSGA_METHOD, optimize_day, scenario_matrix,
)


DEFAULT_DATE = "2020-01-21"
PRIMARY_METHODS = [DRIVER_METHOD, ML_METHOD, NSGA_METHOD]
OBJECTIVES = [
    ("Electricity cost (USD)", "electricity_cost_usd"),
    ("Peak power (kW)", "peak_power_kw"),
    ("Undelivered energy (kWh)", "undelivered_energy_kwh"),
]
FULL = "███"
PARTIAL = "▌"


@dataclass
class LivePlan:
    vehicles: pd.DataFrame
    slots: list[TimeSlot]
    blocks: list[ChargingInterval]
    reference: pd.DataFrame
    chromosome: list[int] | None
    history: list[dict]
    selection: dict


def prompt(console, message):
    try:
        return console.input(message).strip()
    except EOFError:
        if sys.stdin.isatty():
            raise
        return ""


def section(console, number, title):
    if number > 1:
        prompt(console, "\n[dim]Press Enter to continue…[/dim] ")
    console.print()
    console.rule(f"[bold cyan]SECTION {number}  ·  {title}[/bold cyan]", style="blue")


def table(console, title, columns, *, compact_width=96):
    grid = Table(
        title=title, title_style="bold", title_justify="left",
        box=box.ROUNDED, header_style="bold cyan",
        padding=(0, 1 if console.width >= compact_width else 0),
    )
    for heading, align in columns:
        grid.add_column(heading, justify=align, no_wrap=True)
    return grid


def choose_date(console, counts):
    dates = sorted(counts)
    console.rule("[bold cyan]EV charging optimization[/bold cyan]", style="blue")
    console.print("Available test dates  [dim]·  EV count in parentheses[/dim]")
    columns = min(4, max(1, console.width // 23))
    menu = Table.grid(padding=(0, 2))
    for _ in range(columns):
        menu.add_column(no_wrap=True)
    entries = [
        Text(f"{index:2}. {date} ({counts[date]:2})",
             style="bold cyan" if date == DEFAULT_DATE else "")
        for index, date in enumerate(dates, 1)
    ]
    for offset in range(0, len(entries), columns):
        menu.add_row(*entries[offset:offset + columns])
    console.print(menu)
    while True:
        choice = prompt(console, f"Date or number [bold cyan]({DEFAULT_DATE})[/bold cyan] > ")
        if not choice:
            return DEFAULT_DATE
        if choice in counts:
            return choice
        if choice.isdecimal() and len(choice) <= 2 and 1 <= int(choice) <= len(dates):
            return dates[int(choice) - 1]
        console.print(f"[yellow]Choose a listed date or a number from 1 to {len(dates)}.[/yellow]")


def prepare_vehicles(data, date):
    """Use the original chromosome order as the EV numbering in every section."""
    vehicles = data.ml_schedules.loc[data.ml_schedules["date"] == date].copy()
    order = pd.read_csv(data.experiment.results / "chromosome_order.csv", dtype={"session_id": str})
    order = order.loc[order["date"] == date].sort_values("gene_index")
    if order["session_id"].tolist() != sorted(vehicles["session_id"]):
        raise ValueError("The saved gene order differs from the optimizer's vehicle order.")
    vehicles = vehicles.set_index("session_id").loc[order["session_id"]].reset_index()
    vehicles["ev"] = [f"EV{index}" for index in order["gene_index"]]
    forecasts = data.predictions.loc[vehicles["session_id"]]
    vehicles["predicted_departure_time"] = forecasts["predicted_departure_time"].to_numpy()
    planning_time = forecasts["planning_time"].iloc[0]
    return vehicles, forecasts, make_slots(planning_time)


def clock_time(timestamp, planning_time):
    if pd.isna(timestamp):
        return "—"
    days = (timestamp.date() - planning_time.date()).days
    return timestamp.strftime("%H:%M:%S") + (f" {days:+d}d" if days else "")


def show_instance(console, date, vehicles, slots, scenario_count):
    section(console, 1, "Scheduling instance")
    details = table(console, "Morning batch", [("Parameter", "left"), ("Value", "right")],
                    compact_width=48)
    for label, value in [
        ("Selected date", date),
        ("Eligible EVs", str(len(vehicles))),
        ("Planning window", f"{slots[0].start:%H:%M} – {slots[-1].end:%H:%M}"),
        ("Charger power per EV", f"{CHARGER_POWER_KW:.2f} kW"),
        ("Station capacity", f"{MAX_POWER_KW:.2f} kW"),
        ("Maximum simultaneous EVs", str(MAX_ACTIVE)),
        ("Total requested energy", f"{vehicles['requested_energy_kwh'].sum():,.2f} kWh"),
        ("Departure scenarios", str(scenario_count)),
    ]:
        details.add_row(label, value)
    console.print(details)
    tariffs = table(console, "Electricity tariffs", [("Local time", "left"), ("USD/kWh", "right")],
                    compact_width=40)
    for price, group in groupby(slots, key=lambda slot: slot.tariff):
        period = list(group)
        tariffs.add_row(f"{period[0].start:%H:%M} – {period[-1].end:%H:%M}", f"{price:.2f}")
    console.print(tariffs)
    console.print(f"[dim]All times use {TIMEZONE}.  +1d means the following day.[/dim]")


def show_inputs(console, vehicles, planning_time, data):
    section(console, 2, "Input vehicle information")
    grid = table(console, "Selected day  ·  Verified Random Forest predictions", [
        ("EV", "left"), ("Station ID", "left"), ("Arrival", "center"),
        ("Request\nkWh", "right"), ("Stated\ndeparture", "center"),
        ("ML-predicted\ndeparture", "center"), ("Required\nminutes", "right"),
    ], compact_width=92)
    for row in vehicles.itertuples(index=False):
        minutes = charging_duration(row.requested_energy_kwh).total_seconds() / 60
        grid.add_row(
            row.ev, row.station_id, clock_time(row.connection_time, planning_time),
            f"{row.requested_energy_kwh:.2f}",
            clock_time(row.driver_stated_departure_time, planning_time),
            clock_time(row.predicted_departure_time, planning_time), f"{minutes:.2f}",
        )
    console.print(grid)
    console.print()
    console.print("[bold blue]SAVED[/]  ·  Departure prediction performance — All 588 test sessions")
    performance = table(console, None, [
        ("Estimate", "left"), ("MAE (min)", "right"), ("Within 60 min", "right"),
    ], compact_width=55)
    for method, row in data.performance.iterrows():
        label = {
            "driver_stated": "Driver-stated departure",
            "driver_median": "Driver-specific median",
        }.get(method, f"{data.experiment.label} Random Forest")
        performance.add_row(label, f"{row.mae_min:.2f}", f"{row.within_60_pct:.2f}%")
    console.print(performance)
    console.print("MAE is the mean absolute departure error in minutes.\n"
                  "Energy fulfillment is the percentage of requested kWh delivered.")


def comparison_table(console, title, frame, evaluation, overall=False, show_control=False):
    methods = PRIMARY_METHODS.copy()
    if show_control:
        methods.insert(2, SCENARIO_GREEDY)
    rows = frame.set_index("method").loc[methods]
    labels = [METHOD_LABELS[method] for method in methods]
    if console.width < (115 if show_control else 78):
        labels = [
            label.replace("Traditional ", "Traditional\n")
            .replace("ML + ", "ML +\n")
            .replace("Scenario-aware ", "Scenario-aware\n")
            for label in labels
        ]
    grid = table(
        console, title,
        [("Metric", "left"), *[(label, "right") for label in labels]],
        compact_width=115 if show_control else 83,
    )
    for label, metric in OBJECTIVES:
        if overall:
            field = {
                "electricity_cost_usd": "total_electricity_cost_usd",
                "peak_power_kw": "mean_daily_peak_power_kw",
                "undelivered_energy_kwh": "total_undelivered_energy_kwh",
            }[metric]
            if metric == "peak_power_kw":
                label = "Mean daily peak (kW)"
        else:
            field = f"{evaluation}_{metric}"
        values = rows[field]
        minimum = values.min()
        grid.add_row(label, *[
            Text(f"{value:,.2f}", style="bold green" if value <= minimum + OBJECTIVE_TOLERANCE else "")
            for value in values
        ])
    grid.add_section()
    if overall:
        grid.add_row("Maximum peak (kW)", *[f"{v:.2f}" for v in rows["maximum_peak_power_kw"]])
    prefix = "" if overall else f"{evaluation}_"
    violations = "constraint_violations" if overall else (
        "scenario_constraint_violations" if evaluation == "expected" else "recorded_constraint_violations"
    )
    grid.add_row("Energy fulfillment (%)", *[
        f"{value:.2f}" for value in rows[prefix + "energy_fulfillment_pct"]
    ])
    grid.add_row("Fully charged vehicles", *[
        f"{value:.2f}" if evaluation == "expected" else str(int(value))
        for value in rows[prefix + "fully_charged_vehicles"]
    ])
    grid.add_row("Constraint violations", *[str(int(v)) for v in rows[violations]])
    console.print(grid)


def show_results(console, data, date=None, show_control=False):
    if date:
        section(console, 3, "Daily method comparison")
        console.print(f"[bold blue]SAVED[/]  ·  {date}  ·  {data.vehicle_counts[date]} EVs")
        frame = data.daily.loc[data.daily["date"] == date]
    else:
        section(console, 7, "Overall results")
        console.print(
            f"[bold blue]SAVED[/]  ·  {len(data.vehicle_counts)} test dates  ·  "
            f"{sum(data.vehicle_counts.values())} charging sessions"
        )
        frame = data.comparison
    for evaluation, title in [
        ("expected", "Expected under uncertainty"),
        ("recorded", "Recorded departures"),
    ]:
        subset = frame if date else frame.loc[frame["evaluation"] == evaluation]
        comparison_table(console, f"{title}  ·  {data.experiment.label}", subset, evaluation,
                         overall=date is None, show_control=show_control)
    console.print("[green]Green[/] marks the lowest cost, peak and undelivered energy, including ties.")
    console.print("[dim]Expected fully charged counts are averages across departure scenarios.[/dim]")


def run_live(data: DemoData, date, vehicles, forecasts):
    matrix = scenario_matrix(data.scenarios, date, vehicles["session_id"].tolist())
    driver = data.driver_schedules.loc[data.driver_schedules["date"] == date]
    # Suppress only the batch runner's progress line during the Rich walkthrough.
    with redirect_stdout(StringIO()):
        (_, slots, _, plans), fronts, history, selection = optimize_day(
            date, vehicles, driver, forecasts, matrix, smoke=False,
        )
    _, blocks, _, reference, outcomes, _ = next(plan for plan in plans if plan[0] == NSGA_METHOD)
    selected = next((row for row in fronts if row["selected"]), None)
    chromosome = json.loads(selected["chromosome"]) if selected else None
    by_session = {block.session_id: block for block in blocks}
    rows = vehicles.drop(columns=["scheduled_start", "scheduled_end"]).join(outcomes, on="session_id")
    rows["scheduled_start"] = rows["session_id"].map({sid: b.start for sid, b in by_session.items()})
    rows["scheduled_end"] = rows["session_id"].map({sid: b.end for sid, b in by_session.items()})
    rows["planned_energy_kwh"] = rows["session_id"].map({
        sid: interval_energy(block.start, block.end) for sid, block in by_session.items()
    }).fillna(0.0)
    live = LivePlan(rows, slots, blocks, reference, chromosome, history, selection)
    verify_live(data, date, live)
    return live


def verify_live(data, date, live):
    """Check the live plan and replay against the saved Stage 6 experiment."""
    saved = data.daily.loc[
        (data.daily["date"] == date) & (data.daily["method"] == NSGA_METHOD)
    ].iloc[0]
    for field, source_field in [
        ("electricity_cost_usd", "electricity_cost_usd"),
        ("peak_power_kw", "peak_power_kw"),
        ("undelivered_energy_kwh", "undelivered_energy_kwh"),
        ("requested_energy_delivered_pct", "energy_fulfillment_pct"),
        ("fully_charged_vehicle_count", "fully_charged_vehicles"),
    ]:
        if not np.isclose(live.reference[field].mean(), saved[f"expected_{source_field}"], rtol=0, atol=1e-7):
            raise ValueError(f"The live {field} disagrees with the saved experiment.")
    if live.reference["constraint_violations"].sum() != saved["scenario_constraint_violations"]:
        raise ValueError("The live constraint checks disagree with the saved experiment.")

    saved_rows = pd.read_csv(
        data.experiment.results / "charging_schedules.csv",
        usecols=["date", "method", "session_id", "station_id", "scheduled_start", "scheduled_end",
                 "planned_energy_kwh", "expected_delivered_energy_kwh", "expected_undelivered_energy_kwh",
                 "start_slot_gene"],
        dtype={"session_id": str, "station_id": str},
    )
    saved_rows = saved_rows.loc[
        (saved_rows["date"] == date) & (saved_rows["method"] == NSGA_METHOD)
    ].set_index("session_id").loc[live.vehicles["session_id"]]
    for field in ["scheduled_start", "scheduled_end"]:
        timestamps = pd.to_datetime(saved_rows[field], format="mixed", utc=True)
        received = pd.to_datetime(live.vehicles[field], utc=True)
        if not timestamps.reset_index(drop=True).equals(received.reset_index(drop=True)):
            raise ValueError(f"The live {field} differs from the saved allocation.")
    for field in ["planned_energy_kwh", "expected_delivered_energy_kwh", "expected_undelivered_energy_kwh"]:
        np.testing.assert_allclose(live.vehicles[field], saved_rows[field], rtol=0, atol=1e-7)
    if live.chromosome is not None and live.chromosome != saved_rows["start_slot_gene"].tolist():
        raise ValueError("The live chromosome differs from the saved vehicle allocations.")
    details = data.selections.loc[date]
    if live.chromosome != json.loads(details["chromosome"]):
        raise ValueError("The live chromosome differs from the selected Pareto solution.")
    if (
        (live.chromosome is not None and details["selected_pareto_id"] != live.selection["selected_pareto_id"])
        or details["baseline_retained"] != live.selection["baseline_retained"]
        or details["pareto_solution_count"] != live.selection["pareto_solution_count"]
        or live.history[0]["population_size"] != POPULATION_SIZE
        or live.history[-1]["generation"] != GENERATIONS
    ):
        raise ValueError("The live Pareto selection differs from Stage 6.")


def show_schedule(console, live):
    compact = console.width < 88
    delivered = "Mean\nserved" if compact else "Expected\ndelivered"
    unmet = "Mean\nunmet" if compact else "Expected\nunmet"
    grid = table(console, f"Energy in kWh  ·  Expected values averaged over {len(live.reference)} scenarios", [
        ("EV", "left"), ("Station ID", "left"), ("ML exit", "center"),
        ("Start", "center"), ("End", "center"), ("Request", "right"),
        ("Planned", "right"), (delivered, "right"), (unmet, "right"),
    ], compact_width=105)
    ordered = live.vehicles.sort_values("scheduled_start", kind="stable", na_position="last")
    for row in ordered.itertuples(index=False):
        grid.add_row(
            row.ev, row.station_id, clock_time(row.predicted_departure_time, live.slots[0].start),
            clock_time(row.scheduled_start, live.slots[0].start),
            clock_time(row.scheduled_end, live.slots[0].start),
            f"{row.requested_energy_kwh:.2f}", f"{row.planned_energy_kwh:.2f}",
            f"{row.expected_delivered_energy_kwh:.2f}", f"{row.expected_undelivered_energy_kwh:.2f}",
        )
    console.print(grid)
    console.print("[dim]ML exit = predicted departure. A dash means the EV was unscheduled.[/dim]")


def show_matrix(console, live):
    section(console, 5, "Visual charging timetable")
    console.print(
        f"[bold magenta]LIVE PLAN[/]  ·  {live.slots[0].start:%H:%M}–{live.slots[-1].end:%H:%M}"
        f"  ·  Station limit [bold]{MAX_POWER_KW:.2f} kW[/]"
    )
    console.print(f"[bold green]{FULL}[/] Full slot    [bright_green]{PARTIAL}[/] Partial slot    Empty = idle")
    blocks = {block.session_id: block for block in live.blocks}
    power = [summarize_slot(live.blocks, slot)[:2] for slot in live.slots]
    slot_hours = SLOT_MINUTES / 60
    # A narrow terminal gets two consecutive panels with the same vehicle order.
    panel_size = 16 if console.width >= 108 else 8
    for offset in range(0, len(live.slots), panel_size):
        subset = live.slots[offset:offset + panel_size]
        grid = table(console, "Planned charging  ·  Slot start times", [
            ("Vehicle", "left"), *[(f"{slot.start:%H:%M}", "center") for slot in subset],
        ], compact_width=140 if panel_size == 16 else 77)
        for vehicle in live.vehicles.itertuples(index=False):
            block = blocks.get(vehicle.session_id)
            cells = []
            for slot in subset:
                if block is None or block.start >= slot.end or block.end <= slot.start:
                    cells.append("")
                elif block.start <= slot.start and block.end >= slot.end:
                    cells.append(Text(FULL, style="bold green"))
                else:
                    cells.append(Text(PARTIAL, style="bright_green"))
            grid.add_row(vehicle.ev, *cells)
        loads = power[offset:offset + panel_size]
        grid.add_section()
        grid.add_row("Avg kW", *[f"{energy / slot_hours:.2f}" for energy, _ in loads])
        grid.add_row("Peak kW", *[f"{peak:.2f}" for _, peak in loads], style="bold")
        console.print(grid)
    console.print(
        f"Maximum planned power [bold]{max(peak for _, peak in power):.2f} kW[/] "
        f"of [bold]{MAX_POWER_KW:.2f} kW[/]."
    )
    console.print("[dim]The expected peak averages scenario peaks after simulated departures.[/dim]")


def show_ga_summary(console, live, saved_day):
    section(console, 6, "DEAP NSGA-II optimization summary")
    console.print("[bold magenta]LIVE[/]  ·  Selected chromosome in vehicle order")
    if live.chromosome is None:
        console.print("ML baseline retained. No Pareto chromosome was selected.")
    else:
        per_row = max(1, (console.width - 13) // 5)
        for offset in range(0, len(live.chromosome), per_row):
            genes = live.chromosome[offset:offset + per_row]
            names = live.vehicles["ev"].iloc[offset:offset + per_row]
            grid = table(console, None, [("Vehicle", "left"), *[(ev, "center") for ev in names]],
                         compact_width=999)
            grid.add_row("Start slot", *[str(gene) for gene in genes])
            console.print(grid)
        console.print("[dim]1 = 10:00, 2 = 10:30, …, 16 = 17:30. Gene 0 means unscheduled.[/dim]")

    stats = table(console, "Live run", [("Parameter", "left"), ("Value", "right")], compact_width=36)
    for label, value in [
        ("Population size", live.history[0]["population_size"]),
        ("Generations", live.history[-1]["generation"]),
        ("Random seed", RANDOM_SEED),
        ("Pareto solutions", live.selection["pareto_solution_count"]),
        ("Selected Pareto ID", live.selection["selected_pareto_id"] or "—"),
        ("Constraint violations", live.reference["constraint_violations"].sum()),
    ]:
        stats.add_row(label, str(value))
    console.print(stats)
    changes = table(console, "Expected objectives  ·  Saved ML + Greedy versus live DEAP NSGA-II", [
        ("Metric", "left"), ("ML + Greedy", "right"), (METHOD_LABELS[NSGA_METHOD], "right"), ("Change", "right")
    ])
    baseline = saved_day.loc[saved_day["method"] == ML_METHOD].iloc[0]
    for label, field in OBJECTIVES:
        previous = baseline["expected_" + field]
        current = live.reference[field].mean()
        if abs(previous - current) <= OBJECTIVE_TOLERANCE:
            change = Text("0.00% tie")
        else:
            amount = f"{abs(100 * (previous - current) / previous):.2f}%" if previous else "n/a"
            change = (Text(f"{amount} improvement", style="bold green") if current < previous
                      else Text(f"{amount} deterioration", style="bold yellow"))
        changes.add_row(label, f"{previous:.2f}", f"{current:.2f}", change)
    console.print(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=EXPERIMENTS, default="v4", help="Saved experiment (default: v4)")
    parser.add_argument("--show-control", action="store_true", help="Include ML + Scenario-aware Greedy")
    args = parser.parse_args()
    console = Console(highlight=False)
    data = load_demo_data(args.version)
    console.print(f"[bold cyan]{data.experiment.label} Random Forest[/]  ·  DEAP NSGA-II")
    date = choose_date(console, data.vehicle_counts)
    vehicles, forecasts, slots = prepare_vehicles(data, date)
    show_instance(console, date, vehicles, slots, data.scenarios["scenario_id"].nunique())
    show_inputs(console, vehicles, slots[0].start, data)
    show_results(console, data, date, show_control=args.show_control)

    section(console, 4, "DEAP NSGA-II charging timetable")
    console.print("[bold magenta]LIVE[/]  ·  Running DEAP NSGA-II and replaying the saved scenarios…")
    live = run_live(data, date, vehicles, forecasts)
    selected_id = data.selections.at[date, "selected_pareto_id"]
    console.print(
        f"[green]Verified {data.experiment.label} schedule #{int(selected_id)} "
        "and objectives against saved results.[/green]"
    )
    show_schedule(console, live)
    show_matrix(console, live)
    show_ga_summary(console, live, data.daily.loc[data.daily["date"] == date])
    show_results(console, data, show_control=args.show_control)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nDemo closed.")
