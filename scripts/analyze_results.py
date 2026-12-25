"""Stage 7: analyze and plot the saved Stage 6 test results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from demo_data import EXPERIMENTS, load_demo_data
from optimize_charging import DRIVER_METHOD, METHOD_LABELS, ML_METHOD, NSGA_METHOD, SCENARIO_GREEDY


EXAMPLE_DATE = "2020-01-21"
TOLERANCE = 1e-7
PRIMARY_METHODS = [DRIVER_METHOD, ML_METHOD, NSGA_METHOD]
BASELINES = [ML_METHOD, SCENARIO_GREEDY]
OBJECTIVES = [
    ("electricity_cost_usd", "Electricity cost", "USD"),
    ("peak_power_kw", "Daily peak power", "kW"),
    ("undelivered_energy_kwh", "Undelivered energy", "kWh"),
]
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#a7b0be",
    "axes.labelcolor": "#253451",
    "text.color": "#192840",
    "xtick.color": "#34445d",
    "ytick.color": "#34445d",
    "grid.color": "#dbe2ec",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
}


def comparison_tables(comparison, daily):
    """Verify the aggregate tables against the 37 paired daily records."""
    dates = set(daily["date"])
    if len(dates) != 37 or daily.duplicated(["method", "date"]).any():
        raise ValueError("Expected one daily result per method on 37 dates.")
    if set(daily["method"]) != set(METHOD_LABELS) or any(
        set(days["date"]) != dates for _, days in daily.groupby("method")
    ):
        raise ValueError("The four methods do not share the same test dates.")
    if len(comparison) != 8 or comparison.duplicated(["evaluation", "method"]).any():
        raise ValueError("Expected one comparison row per evaluation and method.")

    daily = daily.set_index(["method", "date"])
    tables = {}
    for evaluation in ["expected", "recorded"]:
        table = (
            comparison.loc[comparison["evaluation"] == evaluation]
            .set_index("method").loc[list(METHOD_LABELS)].drop(columns="evaluation")
        )
        for method, row in table.iterrows():
            days = daily.loc[method]
            requested = days["requested_energy_kwh"].sum()
            delivered = days[f"{evaluation}_delivered_energy_kwh"].sum()
            max_peak_column = (
                "maximum_scenario_peak_power_kw" if evaluation == "expected"
                else "recorded_peak_power_kw"
            )
            metrics = {
                "scheduling_instances": len(days),
                "eligible_vehicle_count": days["eligible_vehicle_count"].sum(),
                "requested_energy_kwh": requested,
                "total_electricity_cost_usd": days[f"{evaluation}_electricity_cost_usd"].sum(),
                "mean_daily_peak_power_kw": days[f"{evaluation}_peak_power_kw"].mean(),
                "maximum_peak_power_kw": days[max_peak_column].max(),
                "total_undelivered_energy_kwh": days[f"{evaluation}_undelivered_energy_kwh"].sum(),
                "delivered_energy_kwh": delivered,
                "energy_fulfillment_pct": 100 * delivered / requested,
                "fully_charged_vehicles": days[f"{evaluation}_fully_charged_vehicles"].sum(),
                "constraint_violations": days[
                    "scenario_constraint_violations" if evaluation == "expected"
                    else "recorded_constraint_violations"
                ].sum(),
            }
            np.testing.assert_allclose(
                row[list(metrics)].to_numpy(float), list(metrics.values()),
                rtol=0, atol=TOLERANCE, err_msg=f"{evaluation} aggregate for {method}",
            )
        tables[evaluation] = table.rename(index=METHOD_LABELS).reset_index()
    return tables


def paired_daily_comparisons(daily):
    rows = []
    for evaluation in ["expected", "recorded"]:
        for column, label, unit in OBJECTIVES:
            paired = daily.pivot(index="date", columns="method", values=f"{evaluation}_{column}")
            for baseline in BASELINES:
                differences = paired[NSGA_METHOD] - paired[baseline]
                if not np.isfinite(differences).all():
                    raise ValueError(f"Non-finite paired differences for {evaluation} {label}.")
                rows.append({
                    "evaluation": evaluation,
                    "comparator": METHOD_LABELS[baseline],
                    "objective": label,
                    "unit": unit,
                    "test_dates": len(differences),
                    "nsga_ii_better_days": (differences < -TOLERANCE).sum(),
                    "tied_days": (differences.abs() <= TOLERANCE).sum(),
                    "nsga_ii_worse_days": (differences > TOLERANCE).sum(),
                    "median_daily_difference_nsga_ii_minus_comparator": differences.median(),
                })
    return pd.DataFrame(rows)


def january_example(fronts, selections, history, daily):
    front = fronts.loc[fronts["date"] == EXAMPLE_DATE]
    selection = selections.set_index("date").loc[EXAMPLE_DATE]
    history = history.loc[history["date"] == EXAMPLE_DATE].sort_values("generation")
    if history["generation"].tolist() != list(range(101)) or front["selected"].sum() != 1:
        raise ValueError("The January 21 front or convergence history is incomplete.")
    selected = front.loc[front["selected"]].iloc[0]
    columns = [f"expected_{objective}" for objective, _, _ in OBJECTIVES]
    values = front[columns].to_numpy()
    low = values.min(axis=0)
    span = values.max(axis=0) - low
    normalized = np.divide(values - low, span, out=np.zeros_like(values), where=span > 1e-9)
    scores = normalized.mean(axis=1)
    np.testing.assert_allclose(scores, front["normalized_compromise_score"], rtol=0, atol=TOLERANCE)

    days = daily.loc[daily["date"] == EXAMPLE_DATE].set_index("method")
    baseline = days.loc[ML_METHOD]
    threshold = baseline["expected_undelivered_energy_kwh"]
    eligible = front["expected_undelivered_energy_kwh"].le(threshold + TOLERANCE)
    if (
        not eligible.equals(front["meets_baseline_fulfillment"])
        or eligible.sum() != selection["fulfillment_feasible_pareto_count"]
        or len(front) != selection["pareto_solution_count"]
        or selected["pareto_id"] != selection["selected_pareto_id"]
        or not selected["meets_baseline_fulfillment"]
        or abs(threshold - selection["baseline_expected_undelivered_kwh"]) > TOLERANCE
        or abs(selected["normalized_compromise_score"] - scores[eligible].min()) > TOLERANCE
    ):
        raise ValueError("The January 21 selection does not match its recorded rule.")
    np.testing.assert_allclose(
        selected[columns].to_numpy(float),
        days.loc[NSGA_METHOD, columns].to_numpy(float), rtol=0, atol=TOLERANCE,
    )
    final_columns = [
        "compromise_expected_cost_usd", "compromise_expected_peak_kw",
        "compromise_expected_undelivered_kwh",
    ]
    np.testing.assert_allclose(
        history.iloc[-1][final_columns].to_numpy(float), selected[columns].to_numpy(float),
        rtol=0, atol=TOLERANCE,
    )
    return front, selected, history, baseline


def save_figure(fig, path):
    """Export a print-resolution image and a scalable PDF with embedded fonts."""
    fig.savefig(path, dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), format="pdf", facecolor="white")
    plt.close(fig)


def plot_comparison(table, evaluation, path, version):
    """Plot the three coursework approaches using verified aggregate values."""
    metrics = [
        ("(a) Total electricity cost (USD)", "total_electricity_cost_usd"),
        ("(b) Mean daily peak power (kW)", "mean_daily_peak_power_kw"),
        ("(c) Total undelivered energy (kWh)", "total_undelivered_energy_kwh"),
    ]
    rows = table.set_index("method").loc[[METHOD_LABELS[key] for key in PRIMARY_METHODS]]
    if not rows["scheduling_instances"].eq(37).all() or not rows["eligible_vehicle_count"].eq(588).all():
        raise ValueError("The coursework figures require the entire held-out test cohort.")
    colors = ["#46688A", "#C57924", "#007C72"]
    labels = ["Traditional\nGreedy", "ML +\nGreedy", "ML +\nNSGA-II"]
    title = (
        "Expected performance under uncertainty" if evaluation == "expected"
        else "Performance using recorded departures"
    )
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.8))
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.16, top=0.75, wspace=0.25)
        fig.text(0.06, 0.91, title, fontsize=17, weight="bold")
        fig.text(0.06, 0.846, f"{version} Random Forest   |   37 test dates   |   588 sessions   |   DEAP NSGA-II",
                 fontsize=10, color="#475569")
        for ax, (heading, column) in zip(axes, metrics):
            values = rows[column].to_numpy()
            bars = ax.bar(range(3), values, width=0.62, color=colors)
            ax.set_title(heading, fontsize=11, loc="left", fontweight="bold", pad=12)
            ax.set_xticks(range(3), labels)
            ax.set_ylim(0, max(values) * 1.2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(axis="both", length=0, pad=6)
            ax.grid(axis="y")
            ax.bar_label(bars, fmt="{:,.2f}", padding=4, fontsize=10, fontweight="bold")
        save_figure(fig, path)


def plot_pareto(front, selected, baseline, path, version):
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(8.6, 5.5), layout="constrained")
        energy = "expected_undelivered_energy_kwh"
        cost = "expected_electricity_cost_usd"
        peak = "expected_peak_power_kw"
        eligible = front["meets_baseline_fulfillment"]
        norm = Normalize(vmin=front[energy].min(), vmax=front[energy].max())
        for subset, marker, size, edge in [
            (front.loc[~eligible], "o", 32, "none"),
            (front.loc[eligible], "D", 50, "#1e293b"),
        ]:
            points = ax.scatter(
                subset[cost], subset[peak], c=subset[energy], norm=norm, cmap="viridis",
                marker=marker, s=size, edgecolors=edge, linewidths=0.6, zorder=3,
            )
        ax.scatter(
            selected[cost], selected[peak], c=[selected[energy]], norm=norm, cmap="viridis",
            marker="*", s=300, edgecolors="#f97316", linewidths=1.8, zorder=5,
        )
        ax.annotate(
            f"Selected #{int(selected['pareto_id'])}\nScore {selected['normalized_compromise_score']:.4f}",
            (selected[cost], selected[peak]), xytext=(-75, 11), textcoords="offset points",
            ha="right", va="center", fontsize=9,
            arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#dbe2ec"},
            zorder=6,
        )
        fig.suptitle(f"{version} RF  |  January 21, 2020  |  DEAP NSGA-II Pareto front", fontsize=16, fontweight="bold")
        ax.set_title(
            f"{eligible.sum()} of {len(front)} schedules met the "
            f"{baseline['expected_energy_fulfillment_pct']:.2f}% fulfillment requirement",
            fontsize=10, loc="left", pad=12,
        )
        ax.set(xlabel="Expected electricity cost (USD)", ylabel="Expected daily peak power (kW)")
        ax.grid(True)
        ax.margins(x=0.07, y=0.07)
        handles = [
            Line2D([], [], marker="o", linestyle="", color="#526581", label="Below fulfillment requirement"),
            Line2D([], [], marker="D", linestyle="", color="#526581", label="Meets fulfillment requirement"),
            Line2D([], [], marker="*", linestyle="", color="#f97316", markersize=12, label="Selected schedule"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=8.5)
        colorbar = fig.colorbar(points, ax=ax, pad=0.025)
        colorbar.set_label("Expected undelivered energy (kWh)")
        save_figure(fig, path)


def plot_convergence(history, path, version):
    panels = [
        ("Expected electricity cost", "USD", "cost_usd"),
        ("Expected daily peak power", "kW", "peak_kw"),
        ("Expected undelivered energy", "kWh", "undelivered_kwh"),
    ]
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.6, 7.2))
        fig.subplots_adjust(top=0.81, bottom=0.10, left=0.13, right=0.97, hspace=0.45)
        fig.text(0.13, 0.956, f"DEAP NSGA-II convergence  |  {version} RF",
                 fontsize=16, fontweight="bold")
        fig.text(0.13, 0.918, "January 21, 2020   |   Generation 0 is the initial population.",
                 fontsize=9.5)
        generation = history["generation"]
        for ax, (title, units, suffix) in zip(axes, panels):
            ax.plot(
                generation, history[f"minimum_expected_{suffix}"], color="#526581",
                linestyle=(0, (4, 3)), linewidth=1.7, label="Independent objective minimum",
            )
            compromise = history[f"compromise_expected_{suffix}"]
            ax.plot(generation, compromise, color="#007f78", linewidth=2,
                    label="Fulfillment-qualified compromise")
            ax.scatter(generation.iloc[-1], compromise.iloc[-1], color="#007f78",
                       edgecolors="white", linewidths=0.6, s=42, zorder=4)
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_ylabel(units)
            ax.grid(axis="y")
            ax.set_xlim(-1, 101)
        axes[-1].set_xlabel("Generation")
        axes[-1].set_xticks(np.arange(0, 101, 10))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.12, 0.893),
                   ncol=2, frameon=False, fontsize=9)
        save_figure(fig, path)


def build_summary(tables, selections, front, selected, history, baseline, version):
    expected = tables["expected"].set_index("method")
    nsga = expected.loc[METHOD_LABELS[NSGA_METHOD]]
    ml = expected.loc[METHOD_LABELS[ML_METHOD]]
    scenario = expected.loc[METHOD_LABELS[SCENARIO_GREEDY]]
    best_unrestricted = front.loc[front["normalized_compromise_score"].idxmin()]
    start = history.iloc[0]
    finish = history.iloc[-1]
    return f"""# {version} Random Forest and DEAP NSGA-II

All four methods used the same 37 test dates, 588 vehicle sessions and 50 saved scenarios per date. Expected totals sum daily scenario means. Mean daily peak averages the instantaneous peak of each run. The recorded evaluation replays the selected schedules using recorded departures. All four methods had zero violations in both evaluations.

## Trade-offs

- **Traditional Greedy** used driver-stated deadlines and had the second-lowest total cost in both evaluations.
- **ML + Greedy** had the lowest total cost and higher energy fulfillment than Traditional Greedy.
- **ML + Scenario-aware Greedy** served the most requested energy, at the highest cost and mean daily peak.
- **ML + DEAP NSGA-II** had the lowest mean daily peak. Against ML + Greedy it reduced expected mean daily peak by {ml['mean_daily_peak_power_kw'] - nsga['mean_daily_peak_power_kw']:.2f} kW and undelivered energy by {ml['total_undelivered_energy_kwh'] - nsga['total_undelivered_energy_kwh']:.2f} kWh at an additional expected cost of USD {nsga['total_electricity_cost_usd'] - ml['total_electricity_cost_usd']:.2f}. Against scenario-aware greedy, DEAP saved USD {scenario['total_electricity_cost_usd'] - nsga['total_electricity_cost_usd']:.2f} and left {nsga['total_undelivered_energy_kwh'] - scenario['total_undelivered_energy_kwh']:,.2f} kWh more energy undelivered. The maximum recorded DEAP peak was {tables['recorded'].set_index('method').at[METHOD_LABELS[NSGA_METHOD], 'maximum_peak_power_kw']:.2f} kW.

The two report figures show the three primary coursework methods. The comparison tables also include the scenario-aware control.

- [Expected performance](expected_performance.png) · [Vector PDF](expected_performance.pdf)
- [Recorded performance](recorded_performance.png) · [Vector PDF](recorded_performance.pdf)

## January 21, 2020

The ML + Greedy benchmark required at least **{baseline['expected_energy_fulfillment_pct']:.2f}%** expected fulfillment, equivalent to at most **{baseline['expected_undelivered_energy_kwh']:.2f} kWh** undelivered. {front['meets_baseline_fulfillment'].sum()} of {len(front)} Pareto schedules qualified. The lowest score across the entire front belonged to schedule #{int(best_unrestricted['pareto_id'])} ({best_unrestricted['normalized_compromise_score']:.4f}), which delivered {best_unrestricted['expected_energy_fulfillment_pct']:.2f}% of requested energy.

Each objective was min-max normalized over the full front and given equal weight. Schedule **#{int(selected['pareto_id'])}** had the lowest mean normalized score among qualifying schedules (**{selected['normalized_compromise_score']:.4f}**). It reached **{selected['expected_energy_fulfillment_pct']:.2f}%** fulfillment at **USD {selected['expected_electricity_cost_usd']:.2f}**, with a **{selected['expected_peak_power_kw']:.2f} kW** expected peak and **{selected['expected_undelivered_energy_kwh']:.2f} kWh** undelivered.

The dashed curves in the convergence figure track each objective's minimum independently. The solid curves track the fulfillment-qualified compromise at each generation. From generation 0 to 100, the compromise cost changed from USD {start['compromise_expected_cost_usd']:.2f} to {finish['compromise_expected_cost_usd']:.2f}, peak changed from {start['compromise_expected_peak_kw']:.2f} to {finish['compromise_expected_peak_kw']:.2f} kW, and undelivered energy changed from {start['compromise_expected_undelivered_kwh']:.2f} to {finish['compromise_expected_undelivered_kwh']:.2f} kWh.

## Limitations

The start-slot chromosome fixes charging duration from requested energy and the horizon. It cannot reproduce every earlier greedy block that was shortened by a departure deadline or capacity. It represented {selections['ml_baseline_representable_vehicles'].sum()} of {selections['eligible_vehicle_count'].sum()} ML-greedy blocks and {selections['ml_baseline_seed_used'].sum()} full daily schedules exactly. DEAP NSGA-II was evaluated with one random seed (42), so these results do not estimate variation between GA seeds.

The paired table uses NSGA-II minus the comparator on each date, so a negative median favors NSGA-II. Differences within {TOLERANCE:g} of zero in the reported unit are ties.

- [Expected comparison](expected_comparison.csv)
- [Recorded comparison](recorded_comparison.csv)
- [Paired daily differences](paired_daily_comparison.csv)
- [Pareto figure](pareto_2020-01-21.png)
- [Convergence figure](convergence_2020-01-21.png)
"""


def compare_implementations(input_dir, output_dir):
    """Report the old and new single-seed results when the archive is available."""
    archive = input_dir.parent / "nsga2_numpy_original" / "comparison.csv"
    if not archive.exists():
        return
    old = pd.read_csv(archive).set_index(["method", "evaluation"])
    current = pd.read_csv(input_dir / "comparison.csv").set_index(["method", "evaluation"])
    records = []
    for evaluation in ["expected", "recorded"]:
        for field in [
            "total_electricity_cost_usd", "mean_daily_peak_power_kw",
            "maximum_peak_power_kw", "total_undelivered_energy_kwh", "energy_fulfillment_pct",
        ]:
            original = old.at[("ml_nsga_ii", evaluation), field]
            deap_value = current.at[(NSGA_METHOD, evaluation), field]
            records.append({
                "evaluation": evaluation,
                "metric": field,
                "original_numpy": original,
                "deap": deap_value,
                "deap_minus_original": deap_value - original,
            })
    pd.DataFrame(records).to_csv(
        output_dir / "optimizer_migration.csv", index=False, float_format="%.10f"
    )


def run_analysis(version="v4", output_dir=None):
    data = load_demo_data(version)
    experiment = data.experiment
    input_dir = experiment.results
    daily = data.daily
    tables = comparison_tables(data.comparison, daily)
    paired = paired_daily_comparisons(daily)
    selections = data.selections.reset_index()
    front, selected, history, baseline = january_example(
        pd.read_csv(input_dir / "pareto_fronts.csv"), selections,
        pd.read_csv(input_dir / "convergence_history.csv"), daily,
    )

    if output_dir is None:
        if version == "original":
            print("Verified the original experiment. Use --output-dir for a separate copy.")
            return
        output_dir = experiment.analysis
    output_dir = output_dir.resolve()
    if output_dir != experiment.analysis.resolve() and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Use a new or empty directory to preserve the saved experiment.")
    if output_dir == EXPERIMENTS["original"].analysis.resolve():
        raise ValueError("The original coursework figures are archived. Choose a separate output directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for evaluation, table in tables.items():
        plot_comparison(table, evaluation, output_dir / f"{evaluation}_performance.png", experiment.label)
        table.to_csv(output_dir / f"{evaluation}_comparison.csv", index=False, float_format="%.10f")
    paired.to_csv(output_dir / "paired_daily_comparison.csv", index=False, float_format="%.10f")
    plot_pareto(front, selected, baseline, output_dir / f"pareto_{EXAMPLE_DATE}.png", experiment.label)
    plot_convergence(history, output_dir / f"convergence_{EXAMPLE_DATE}.png", experiment.label)
    summary = build_summary(tables, selections, front, selected, history, baseline, experiment.label)
    if version == "original":
        compare_implementations(input_dir, output_dir)
        if (output_dir / "optimizer_migration.csv").exists():
            summary += "- [Archived NumPy and DEAP results](optimizer_migration.csv)\n"
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"Verified and saved Stage 7 tables, figures, and summary to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=EXPERIMENTS, default="v4")
    parser.add_argument("--input-dir", type=Path, help="Optional check against the selected version's DEAP directory")
    parser.add_argument("--output-dir", type=Path, help="Separate report directory")
    args = parser.parse_args()
    if args.input_dir and args.input_dir.resolve() != EXPERIMENTS[args.version].results.resolve():
        parser.error("--input-dir must match the chosen --version")
    run_analysis(args.version, args.output_dir)


if __name__ == "__main__":
    main()
