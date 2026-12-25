"""DEAP integer NSGA-II and vectorized objectives for contiguous EV charging blocks."""

import random

from deap import algorithms, base, creator, tools
import numpy as np

from charging_simulation import (
    CHARGER_POWER_KW, MAX_POWER_KW, ChargingInterval, charging_duration,
)


POPULATION_SIZE = 100
GENERATIONS = 100
RANDOM_SEED = 42
CROSSOVER_PROBABILITY = 0.90
OBJECTIVE_TOLERANCE = 1e-7
MAX_ACTIVE = int(MAX_POWER_KW / CHARGER_POWER_KW)
ENERGY_PER_MICROSECOND = CHARGER_POWER_KW / 3_600_000_000


class ScenarioObjectives:
    """Precompute each vehicle/start choice under the fixed departure scenarios."""

    def __init__(self, session_ids, requested_energy, slots, departures):
        self.session_ids = list(session_ids)
        self.requested = np.asarray(requested_energy, dtype=float)
        self.slots = slots
        self.n_vehicles = len(self.session_ids)
        self.n_slots = len(slots)
        self.total_requested = self.requested.sum()
        self.vehicle_indices = np.arange(self.n_vehicles)
        origin = slots[0].start
        left = np.array([(slot.start - origin).value for slot in slots])
        right = np.array([(slot.end - origin).value for slot in slots])
        self.start_ns = np.broadcast_to(
            np.r_[0, left], (self.n_vehicles, self.n_slots + 1)
        )
        durations = np.array([charging_duration(value).value for value in self.requested])
        self.end_ns = np.minimum(self.start_ns + durations[:, None], right[-1])
        self.end_ns[:, 0] = 0

        # All blocks start on the grid, so instantaneous peak in a slot is
        # exactly its concurrent charger count at the slot start.
        self.occupancy = (
            (self.start_ns[:, :, None] <= left)
            & (self.end_ns[:, :, None] > left)
        ).astype(np.uint8)

        departure_ns = np.array([
            [(timestamp - origin).value for timestamp in departures[session_id]]
            for session_id in self.session_ids
        ])
        start = self.start_ns[:, :, None]
        end = np.minimum(self.end_ns[:, :, None], departure_ns[:, None, :])
        delivered = np.maximum(0, end - start) // 1000 * ENERGY_PER_MICROSECOND
        delivered = np.minimum(delivered, self.requested[:, None, None])
        self.expected_delivered = delivered.mean(axis=2)

        # Match the reference simulator's microsecond-resolution elapsed time
        # and its exact tariff-weighted intersection with each half-hour slot.
        overlap = np.maximum(
            0, np.minimum(end[:, :, :, None], right) - np.maximum(start[:, :, :, None], left)
        ) // 1000 * ENERGY_PER_MICROSECOND
        tariffs = np.array([slot.tariff for slot in slots])
        self.expected_cost = (overlap * tariffs).sum(axis=3).mean(axis=2)
        self.scenario_active = (
            (start[:, :, :, None] <= left) & (end[:, :, :, None] > left)
        ).astype(np.uint8)

    def evaluate(self, population):
        """Return expected cost, daily instantaneous peak, and unmet energy."""
        population = np.atleast_2d(population)
        selected = (self.vehicle_indices, population)
        cost = self.expected_cost[selected].sum(axis=1)
        delivered = self.expected_delivered[selected].sum(axis=1)
        concurrent = self.scenario_active[selected].sum(axis=1, dtype=np.uint8)
        peak = concurrent.max(axis=2).mean(axis=1) * CHARGER_POWER_KW
        return np.column_stack((cost, peak, np.maximum(0, self.total_requested - delivered)))

    def feasible(self, population):
        population = np.atleast_2d(population)
        counts = self.occupancy[self.vehicle_indices, population].sum(axis=1)
        return (counts <= MAX_ACTIVE).all(axis=1)

    def decode(self, chromosome):
        blocks = []
        for index, gene in enumerate(chromosome):
            if gene:
                start = self.slots[gene - 1].start
                end = min(start + charging_duration(self.requested[index]), self.slots[-1].end)
                blocks.append(ChargingInterval(self.session_ids[index], start, end))
        return blocks

    def encode(self, blocks):
        """Check each interval against the start-gene/full-duration representation."""
        by_session = {block.session_id: block for block in blocks}
        slot_numbers = {slot.start: index + 1 for index, slot in enumerate(self.slots)}
        genes = np.zeros(self.n_vehicles, dtype=np.int16)
        exact = np.ones(self.n_vehicles, dtype=bool)
        for index, session_id in enumerate(self.session_ids):
            block = by_session.get(session_id)
            if block is None:
                continue
            gene = slot_numbers.get(block.start)
            if gene is None:
                exact[index] = False
                continue
            genes[index] = gene
            end = min(
                block.start + charging_duration(self.requested[index]), self.slots[-1].end
            )
            exact[index] = block.end == end
        return genes, exact

    def repair(self, population, rng):
        """Resolve capacity conflicts by moving a start or leaving it unscheduled."""
        repaired = population.copy()
        load = np.zeros((len(repaired), self.n_slots), dtype=np.uint8)
        alternatives = np.arange(1, self.n_slots + 1)
        for index in rng.permutation(self.n_vehicles):
            genes = repaired[:, index]
            planned = self.occupancy[index, genes]
            conflict = np.flatnonzero((load + planned > MAX_ACTIVE).any(axis=1))
            if len(conflict):
                feasible = (
                    load[conflict, None, :] + self.occupancy[index, 1:, :] <= MAX_ACTIVE
                ).all(axis=2)
                distances = np.abs(genes[conflict, None] - alternatives)
                nearest = np.argmin(np.where(feasible, distances, self.n_slots + 1), axis=1)
                genes[conflict] = np.where(feasible.any(axis=1), nearest + 1, 0)
                planned = self.occupancy[index, genes]
            load += planned
        return repaired


def scenario_greedy(objectives, predicted_order):
    """Earliest predicted departure first, maximize expected energy, then minimize cost."""
    chromosome = np.zeros(objectives.n_vehicles, dtype=np.int16)
    load = np.zeros(objectives.n_slots, dtype=np.uint8)
    for index in predicted_order:
        feasible = np.flatnonzero(
            (load + objectives.occupancy[index] <= MAX_ACTIVE).all(axis=1)
        )
        gene = min(
            feasible,
            key=lambda value: (
                -round(objectives.expected_delivered[index, value], 9),
                round(objectives.expected_cost[index, value], 9),
                value,
            ),
        )
        chromosome[index] = gene
        load += objectives.occupancy[index, gene]
    return chromosome


def compromise_scores(values):
    """Equal-weight min-max normalization across the entire Pareto front."""
    low = values.min(axis=0)
    span = values.max(axis=0) - low
    normalized = np.divide(values - low, span, out=np.zeros_like(values), where=span > 1e-9)
    return normalized.mean(axis=1)


def choose_compromise(values, baseline_undelivered):
    scores = compromise_scores(values)
    eligible = np.flatnonzero(values[:, 2] <= baseline_undelivered + OBJECTIVE_TOLERANCE)
    if len(eligible) == 0:
        return None, scores
    chosen = min(
        eligible,
        key=lambda index: (scores[index], values[index, 2], values[index, 0], values[index, 1], index),
    )
    return chosen, scores


def history_row(generation, population, front, baseline_undelivered):
    chosen, scores = choose_compromise(front, baseline_undelivered)
    best = front.min(axis=0)
    return {
        "generation": generation,
        "population_size": len(population),
        "pareto_size": len(front),
        "minimum_expected_cost_usd": best[0],
        "minimum_expected_peak_kw": best[1],
        "minimum_expected_undelivered_kwh": best[2],
        "fulfillment_feasible_count": int((front[:, 2] <= baseline_undelivered + OBJECTIVE_TOLERANCE).sum()),
        "compromise_expected_cost_usd": front[chosen, 0] if chosen is not None else None,
        "compromise_expected_peak_kw": front[chosen, 1] if chosen is not None else None,
        "compromise_expected_undelivered_kwh": front[chosen, 2] if chosen is not None else None,
        "compromise_score": scores[chosen] if chosen is not None else None,
    }


# DEAP uses a negative weight for each objective we minimize.
creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0, -1.0))
creator.create("Individual", list, fitness=creator.FitnessMin)


def build_toolbox(objectives, repair_rng):
    """Register DEAP's integer chromosome and NSGA-II operators for this date."""
    toolbox = base.Toolbox()
    toolbox.register("gene", random.randint, 0, objectives.n_slots)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.gene, n=objectives.n_vehicles)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", objectives.evaluate)
    toolbox.register("repair", objectives.repair, rng=repair_rng)
    toolbox.register("parents", tools.selTournamentDCD)
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=objectives.n_slots,
                     indpb=1 / objectives.n_vehicles)
    toolbox.register("select", tools.selNSGA2, nd="log")
    return toolbox


def repair_and_evaluate(toolbox, population):
    """Batch the expensive numerical work, keeping DEAP individuals and fitness."""
    repaired = toolbox.repair(np.asarray(population, dtype=np.int16))
    values = toolbox.evaluate(repaired)
    for individual, genes, fitness in zip(population, repaired, values, strict=True):
        individual[:] = genes.tolist()
        individual.fitness.values = tuple(map(float, fitness))


def optimize(objectives, seeds, baseline_undelivered):
    """Run DEAP NSGA-II with the same configuration for each independent date."""
    random.seed(RANDOM_SEED)  # DEAP's standard operators use Python's random module.
    toolbox = build_toolbox(objectives, np.random.default_rng(RANDOM_SEED))
    population = toolbox.population(n=POPULATION_SIZE)
    for index, seed in enumerate(seeds):
        if not objectives.feasible(seed).all():
            raise ValueError("An initialization seed violates the capacity constraint.")
        population[index] = creator.Individual(seed.tolist())

    repair_and_evaluate(toolbox, population)
    # The first NSGA-II selection assigns crowding distances for the tournament.
    population = toolbox.select(population, POPULATION_SIZE)
    history = []
    for generation in range(GENERATIONS + 1):
        if generation:
            parents = toolbox.parents(population, POPULATION_SIZE)
            # Every offspring gets a mutation trial with 1/n probability per gene.
            offspring = algorithms.varAnd(
                parents, toolbox, cxpb=CROSSOVER_PROBABILITY, mutpb=1.0
            )
            repair_and_evaluate(toolbox, offspring)
            population = toolbox.select(population + offspring, POPULATION_SIZE)

        front = tools.sortLogNondominated(population, len(population), first_front_only=True)
        values = np.array([individual.fitness.values for individual in front])
        history.append(history_row(generation, population, values, baseline_undelivered))

    # Preserve front order and export only the first copy of each chromosome.
    chromosomes = np.asarray(front, dtype=np.int16)
    _, indices = np.unique(chromosomes, axis=0, return_index=True)
    unique = np.sort(indices)
    if not objectives.feasible(chromosomes[unique]).all():
        raise RuntimeError("An infeasible chromosome survived DEAP NSGA-II.")
    return chromosomes[unique], values[unique], history
