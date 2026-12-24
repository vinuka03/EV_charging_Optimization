"""Local FastAPI demo for the saved results and live one-day optimization."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date as CalendarDate
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
import pandas as pd
from pydantic import BaseModel, Field

from charging_simulation import MAX_POWER_KW, interval_energy
from departure_scenarios import SCENARIO_COUNT, load_fixed_schedules, load_scenarios
from ml_greedy import DRIVER_METHOD, ML_METHOD, load_test_predictions
from optimize_charging import (
    DATA,
    DEFAULT_OUTPUT as SAVED_RESULTS,
    DEFAULT_PREDICTION_DIR,
    DEFAULT_SCENARIOS,
    DEFAULT_SCHEDULES,
    NSGA_METHOD,
    SCENARIO_GREEDY,
    constraint_record,
    optimize_day,
    read_driver_schedules,
    scenario_matrix,
    summarize_comparison,
)


METHOD_LABELS = {
    DRIVER_METHOD: "Driver-stated + Greedy",
    ML_METHOD: "ML + Greedy",
    SCENARIO_GREEDY: "ML + Scenario-aware Greedy",
    NSGA_METHOD: "ML + NSGA-II",
}
NOT_FOUND = {404: {"description": "The date is outside the held-out scheduling instances."}}


class AvailableDate(BaseModel):
    date: CalendarDate
    vehicle_count: int


class ComparisonRow(BaseModel):
    method: str
    method_label: str
    scheduling_instances: int
    eligible_vehicle_count: int
    requested_energy_kwh: float
    total_electricity_cost_usd: float
    mean_daily_peak_power_kw: float
    maximum_peak_power_kw: float
    total_undelivered_energy_kwh: float
    delivered_energy_kwh: float
    energy_fulfillment_pct: float
    fully_charged_vehicles: float
    constraint_violations: int


class SavedComparison(BaseModel):
    date: CalendarDate | None = Field(description="Null denotes the full held-out cohort.")
    scenarios_per_date: int
    expected_scenarios: list[ComparisonRow]
    recorded_departures: list[ComparisonRow]


class OptimizeRequest(BaseModel):
    date: CalendarDate = Field(examples=["2020-01-21"])


class ExpectedObjectives(BaseModel):
    electricity_cost_usd: float
    peak_power_kw: float = Field(description="Mean of the 50 instantaneous daily peaks.")
    undelivered_energy_kwh: float
    energy_fulfillment_pct: float


class VehicleSchedule(BaseModel):
    session_id: str
    station_id: str
    predicted_departure_time: str
    scheduled_start: str | None = Field(description="Local ISO 8601 timestamp, null if unscheduled.")
    scheduled_end: str | None = Field(description="Local ISO 8601 timestamp, null if unscheduled.")
    requested_energy_kwh: float
    planned_energy_kwh: float
    expected_delivered_energy_kwh: float
    expected_undelivered_energy_kwh: float
    expected_electricity_cost_usd: float
    fully_charged_probability: float


class ScheduleSelection(BaseModel):
    selection_source: str
    selected_pareto_id: int | None
    baseline_retained: bool
    baseline_expected_undelivered_kwh: float
    baseline_fulfillment_requirement_met: bool


class ConstraintChecks(BaseModel):
    passed: bool
    evaluations: int
    capacity_limit_kw: float
    maximum_planned_peak_kw: float
    maximum_realized_peak_kw: float
    constraint_violations: int
    violations_by_type: dict[str, int]


class OptimizationResult(BaseModel):
    date: CalendarDate
    eligible_vehicle_count: int
    scenario_count: int
    planning_start: str
    planning_end: str
    expected: ExpectedObjectives
    selection: ScheduleSelection
    constraints: ConstraintChecks
    schedule: list[VehicleSchedule]


@dataclass(frozen=True)
class DemoData:
    vehicle_counts: dict[str, int]
    comparison: pd.DataFrame
    daily: pd.DataFrame
    predictions: pd.DataFrame
    ml_schedules: pd.DataFrame
    driver_schedules: pd.DataFrame
    scenarios: pd.DataFrame


def load_demo_data():
    predictions = load_test_predictions(DEFAULT_PREDICTION_DIR)
    vehicle_counts = predictions.groupby("date", sort=True).size().to_dict()
    ml = load_fixed_schedules(DEFAULT_SCHEDULES, predictions)
    driver = read_driver_schedules(DEFAULT_SCHEDULES)
    scenarios = load_scenarios(DEFAULT_SCENARIOS)
    if (
        len(driver) != len(predictions)
        or set(zip(driver["date"], driver["session_id"]))
        != set(zip(predictions["date"], predictions.index))
        or set(scenarios["date"]) != set(vehicle_counts)
    ):
        raise ValueError("The saved greedy schedules or scenarios differ from the test cohort.")

    daily = pd.read_csv(SAVED_RESULTS / "daily_results.csv")
    expected_pairs = {(method, date) for method in METHOD_LABELS for date in vehicle_counts}
    if (
        len(daily) != len(expected_pairs)
        or set(zip(daily["method"], daily["date"])) != expected_pairs
        or not daily["eligible_vehicle_count"].eq(daily["date"].map(vehicle_counts)).all()
    ):
        raise ValueError("The saved daily results differ from the test cohort.")

    # Stage 7 supplies the display tables. Confirm they match the Stage 6 totals.
    labels_to_methods = {label: method for method, label in METHOD_LABELS.items()}
    comparison = pd.concat([
        pd.read_csv(DATA / "results_analysis" / f"{evaluation}_comparison.csv")
        .assign(evaluation=evaluation)
        for evaluation in ["expected", "recorded"]
    ], ignore_index=True)
    comparison["method"] = comparison["method"].map(labels_to_methods)
    verified = pd.read_csv(SAVED_RESULTS / "comparison.csv")
    keys = ["method", "evaluation"]
    pd.testing.assert_frame_equal(
        comparison[verified.columns].sort_values(keys).reset_index(drop=True),
        verified.sort_values(keys).reset_index(drop=True),
        check_dtype=False, rtol=0, atol=1e-7,
    )
    return DemoData(vehicle_counts, comparison, daily, predictions, ml, driver, scenarios)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.experiment = load_demo_data()
    yield


app = FastAPI(
    title="EV Charging Scheduling Demo",
    description=(
        "Explore the saved held-out comparison and run the existing daily NSGA-II "
        "optimizer on the 50 saved departure scenarios."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def supported_date(data: DemoData, date: CalendarDate) -> str:
    key = date.isoformat()
    if key not in data.vehicle_counts:
        raise HTTPException(
            status_code=404, detail=f"No held-out scheduling instance for {key}. See GET /dates."
        )
    return key


@app.get("/dates")
def list_dates(request: Request) -> list[AvailableDate]:
    """List the held-out dates in chronological order."""
    data: DemoData = request.app.state.experiment
    return [
        AvailableDate(date=CalendarDate.fromisoformat(date), vehicle_count=count)
        for date, count in data.vehicle_counts.items()
    ]


@app.get("/results", responses=NOT_FOUND)
def saved_results(
    request: Request,
    date: Annotated[CalendarDate | None, Query(examples=["2020-01-21"])] = None,
) -> SavedComparison:
    """Return the saved aggregate comparison or the four methods for one date."""
    data: DemoData = request.app.state.experiment
    comparison = data.comparison
    if date is not None:
        key = supported_date(data, date)
        comparison = summarize_comparison(data.daily.loc[data.daily["date"] == key])
    results = comparison.assign(method_label=comparison["method"].map(METHOD_LABELS))
    return SavedComparison(
        date=date,
        scenarios_per_date=SCENARIO_COUNT,
        expected_scenarios=results.loc[results["evaluation"] == "expected"].to_dict("records"),
        recorded_departures=results.loc[results["evaluation"] == "recorded"].to_dict("records"),
    )


@app.post("/optimize", responses=NOT_FOUND)
def optimize_live(body: OptimizeRequest, request: Request) -> OptimizationResult:
    """Run NSGA-II live for one date and replay the selected plan under the saved scenarios."""
    data: DemoData = request.app.state.experiment
    date = supported_date(data, body.date)
    eligible = (
        data.ml_schedules.loc[data.ml_schedules["date"] == date]
        .sort_values("session_id").reset_index(drop=True)
    )
    forecasts = data.predictions.loc[data.predictions["date"] == date]
    driver = data.driver_schedules.loc[data.driver_schedules["date"] == date]
    matrix = scenario_matrix(data.scenarios, date, eligible["session_id"].tolist())
    (_, slots, _, plans), _, _, selection = optimize_day(
        date, eligible, driver, forecasts, matrix, smoke=False
    )
    _, blocks, _, reference, outcomes, _ = next(plan for plan in plans if plan[0] == NSGA_METHOD)
    by_session = {block.session_id: block for block in blocks}
    schedule = []
    for row in eligible.itertuples(index=False):
        block = by_session.get(row.session_id)
        schedule.append(VehicleSchedule(
            session_id=row.session_id,
            station_id=row.station_id,
            predicted_departure_time=forecasts.at[row.session_id, "predicted_departure_time"].isoformat(),
            scheduled_start=block.start.isoformat() if block else None,
            scheduled_end=block.end.isoformat() if block else None,
            requested_energy_kwh=row.requested_energy_kwh,
            planned_energy_kwh=interval_energy(block.start, block.end) if block else 0.0,
            **outcomes.loc[row.session_id].to_dict(),
        ))

    checks = constraint_record(NSGA_METHOD, "scenarios", reference)
    return OptimizationResult(
        date=body.date,
        eligible_vehicle_count=len(eligible),
        scenario_count=len(reference),
        planning_start=slots[0].start.isoformat(),
        planning_end=slots[-1].end.isoformat(),
        expected=ExpectedObjectives(
            electricity_cost_usd=reference["electricity_cost_usd"].mean(),
            peak_power_kw=reference["peak_power_kw"].mean(),
            undelivered_energy_kwh=reference["undelivered_energy_kwh"].mean(),
            energy_fulfillment_pct=reference["requested_energy_delivered_pct"].mean(),
        ),
        selection=ScheduleSelection.model_validate(selection),
        constraints=ConstraintChecks(
            passed=checks["constraint_violations"] == 0,
            evaluations=checks["evaluations"],
            capacity_limit_kw=MAX_POWER_KW,
            maximum_planned_peak_kw=checks["maximum_planned_peak_kw"],
            maximum_realized_peak_kw=checks["maximum_realized_peak_kw"],
            constraint_violations=checks["constraint_violations"],
            violations_by_type={
                key: value for key, value in checks.items()
                if key.endswith("_violations") and key != "constraint_violations"
            },
        ),
        schedule=schedule,
    )
