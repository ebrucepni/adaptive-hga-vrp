import random
import time

from src.adaptive_operator import initialize_operator_scores
from src.benchmark_loader import load_benchmark
from src.config import (
    BENCHMARK_FILE,
    DRONE_COST_COEFF,
    EREF,
    INITIAL_PENALTY,
    ITER_DIV,
    ITER_NI,
    K_CHEAPEST,
    LAMBDA,
    MU,
    NB_ELITE,
    NCLOSE,
    OBJECTIVE,
    OMEGA,
    REPAIR_PROBABILITY,
    TRUCK_COST_COEFF,
    WAIT_DRONE_COEFF,
    WAIT_TRUCK_COEFF,
)
from src.distance import create_distance_matrix
from src.genetic_algorithm import (
    create_individual,
    create_offspring_ahga,
    select_survivors,
    update_biased_fitness,
    update_penalty_coefficient,
)
from src.population import initialize_population


def to_minutes(time_value, time_unit):
    return time_value * 60.0 if time_unit == "hours" else time_value


def individual_min_time(individual):
    return individual["solution"].get("completion_time", individual["cost"])


def best_feasible_individual(feasible_population):
    if not feasible_population:
        return None
    return min(feasible_population, key=individual_min_time)


def build_individuals(routes, instance, distance, penalty_coefficient):
    return [
        create_individual(
            route=route,
            distance=distance,
            drone_endurance=instance["drone_endurance"],
            truck_speed=instance["truck_speed"],
            drone_speed=instance["drone_speed"],
            launch_time=instance["launch_time"],
            retrieve_time=instance["retrieve_time"],
            objective=OBJECTIVE,
            truck_cost_coeff=TRUCK_COST_COEFF,
            drone_cost_coeff=DRONE_COST_COEFF,
            wait_truck_coeff=WAIT_TRUCK_COEFF,
            wait_drone_coeff=WAIT_DRONE_COEFF,
            penalty_coefficient=penalty_coefficient,
            drone_eligible_customers=instance["drone_eligible_customers"],
        )
        for route in routes
    ]


def split_by_feasibility(individuals):
    feasible = []
    infeasible = []
    for individual in individuals:
        target = feasible if individual["solution"].get("is_feasible", False) else infeasible
        target.append(individual)
    return feasible, infeasible


def trim_population(feasible_population, infeasible_population):
    if len(feasible_population) > MU + LAMBDA:
        feasible_population = select_survivors(feasible_population, MU, nb_elite=NB_ELITE)
    if len(infeasible_population) > MU + LAMBDA:
        infeasible_population = select_survivors(infeasible_population, MU, nb_elite=NB_ELITE)
    return feasible_population, infeasible_population


def initialize_individuals(customers, distance, instance, penalty_coefficient):
    routes = initialize_population(
        customers=customers,
        distance=distance,
        population_size=4 * MU,
        k=K_CHEAPEST,
    )
    return build_individuals(routes, instance, distance, penalty_coefficient)


def diversify_population(complete_population, customers, distance, instance, penalty_coefficient):
    keep_count = max(1, MU // 3)
    update_biased_fitness(complete_population)
    elites = sorted(complete_population, key=lambda ind: ind["biased_fitness"])[:keep_count]
    new_individuals = initialize_individuals(customers, distance, instance, penalty_coefficient)
    feasible_population, infeasible_population = split_by_feasibility(elites + new_individuals)
    return (
        select_survivors(feasible_population, MU, nb_elite=NB_ELITE),
        select_survivors(infeasible_population, MU, nb_elite=NB_ELITE),
    )


def add_child_to_population(child, repaired_child, feasible_population, infeasible_population):
    if child["solution"].get("is_feasible", False):
        feasible_population.append(child)
    elif repaired_child is not None and repaired_child["solution"].get("is_feasible", False):
        feasible_population.append(repaired_child)
    else:
        infeasible_population.append(child)
    return feasible_population, infeasible_population


def make_history_row(
    iteration,
    generation_best_penalized,
    global_best_feasible,
    feasible_population,
    infeasible_population,
    penalty_coefficient,
    start_time,
    time_unit,
):
    best_min_time = None
    if global_best_feasible is not None:
        best_min_time = to_minutes(individual_min_time(global_best_feasible), time_unit)

    return {
        "iteration": iteration,
        "generation_best_penalized": to_minutes(generation_best_penalized["cost"], time_unit),
        "global_best_min_time": best_min_time,
        "feasible_population_size": len(feasible_population),
        "infeasible_population_size": len(infeasible_population),
        "penalty_coefficient": penalty_coefficient,
        "runtime_until_now": time.perf_counter() - start_time,
    }


def run_ahga(benchmark_file=None, seed=None, collect_history=False, verbose=False):
    if seed is not None:
        random.seed(seed)

    if benchmark_file is None:
        benchmark_file = BENCHMARK_FILE

    start_time = time.perf_counter()
    instance = load_benchmark(benchmark_file)
    customers = instance["customers"]
    time_unit = instance.get("time_unit", "hours")
    distance = create_distance_matrix(
        instance["nodes"],
        edge_weight_type=instance.get("edge_weight_type"),
    )

    penalty_coefficient = INITIAL_PENALTY
    initial_individuals = initialize_individuals(
        customers,
        distance,
        instance,
        penalty_coefficient,
    )
    feasible_population, infeasible_population = split_by_feasibility(initial_individuals)
    feasible_population = select_survivors(feasible_population, MU, nb_elite=NB_ELITE)
    infeasible_population = select_survivors(infeasible_population, MU, nb_elite=NB_ELITE)

    complete_population = feasible_population + infeasible_population
    update_biased_fitness(complete_population)
    global_best_penalized = min(complete_population, key=lambda ind: ind["cost"])
    global_best_feasible = best_feasible_individual(feasible_population)
    operator_scores = initialize_operator_scores()

    iteration = 0
    iterations_without_improvement = 0
    no_improvement_for_diversification = 0
    history = []

    while iterations_without_improvement < ITER_NI:
        iteration += 1
        complete_population = feasible_population + infeasible_population
        if len(complete_population) < 2:
            break

        update_biased_fitness(complete_population)
        child, repaired_child, operator_scores = create_offspring_ahga(
            complete_population=complete_population,
            distance=distance,
            operator_scores=operator_scores,
            drone_endurance=instance["drone_endurance"],
            truck_speed=instance["truck_speed"],
            drone_speed=instance["drone_speed"],
            launch_time=instance["launch_time"],
            retrieve_time=instance["retrieve_time"],
            objective=OBJECTIVE,
            truck_cost_coeff=TRUCK_COST_COEFF,
            drone_cost_coeff=DRONE_COST_COEFF,
            wait_truck_coeff=WAIT_TRUCK_COEFF,
            wait_drone_coeff=WAIT_DRONE_COEFF,
            penalty_coefficient=penalty_coefficient,
            repair_probability=REPAIR_PROBABILITY,
            drone_eligible_customers=instance["drone_eligible_customers"],
        )
        feasible_population, infeasible_population = add_child_to_population(
            child,
            repaired_child,
            feasible_population,
            infeasible_population,
        )
        feasible_population, infeasible_population = trim_population(
            feasible_population,
            infeasible_population,
        )

        if iteration % 100 == 0:
            penalty_coefficient = update_penalty_coefficient(
                feasible_population=feasible_population,
                infeasible_population=infeasible_population,
                penalty_coefficient=penalty_coefficient,
            )

        complete_population = feasible_population + infeasible_population
        generation_best_penalized = min(complete_population, key=lambda ind: ind["cost"])
        if generation_best_penalized["cost"] < global_best_penalized["cost"]:
            global_best_penalized = generation_best_penalized

        generation_best_feasible = best_feasible_individual(feasible_population)
        if generation_best_feasible is not None and (
            global_best_feasible is None
            or individual_min_time(generation_best_feasible) < individual_min_time(global_best_feasible)
        ):
            global_best_feasible = generation_best_feasible
            iterations_without_improvement = 0
            no_improvement_for_diversification = 0
        else:
            iterations_without_improvement += 1
            no_improvement_for_diversification += 1

        if no_improvement_for_diversification >= ITER_DIV:
            feasible_population, infeasible_population = diversify_population(
                complete_population,
                customers,
                distance,
                instance,
                penalty_coefficient,
            )
            no_improvement_for_diversification = 0

        if collect_history:
            history.append(
                make_history_row(
                    iteration,
                    generation_best_penalized,
                    global_best_feasible,
                    feasible_population,
                    infeasible_population,
                    penalty_coefficient,
                    start_time,
                    time_unit,
                )
            )
        if verbose:
            best_min_time = "n/a"
            if global_best_feasible is not None:
                best_min_time = f"{to_minutes(individual_min_time(global_best_feasible), time_unit):.4f}"
            print(
                f"Iter {iteration} | "
                f"best penalized(min): {to_minutes(generation_best_penalized['cost'], time_unit):.4f} | "
                f"best min time: {best_min_time}"
            )

    best_min_time_minutes = None
    if global_best_feasible is not None:
        best_min_time_minutes = to_minutes(individual_min_time(global_best_feasible), time_unit)

    return {
        "benchmark": instance,
        "best_individual": global_best_feasible,
        "best_min_time_minutes": best_min_time_minutes,
        "best_penalized_individual": global_best_penalized,
        "best_penalized_cost_minutes": to_minutes(global_best_penalized["cost"], time_unit),
        "runtime_seconds": time.perf_counter() - start_time,
        "iterations": iteration,
        "final_penalty": penalty_coefficient,
        "operator_scores": operator_scores,
        "history": history,
        "params": {
            "mu": MU,
            "lambda": LAMBDA,
            "nbElite": NB_ELITE,
            "EREF": EREF,
            "nclose": NCLOSE,
            "omega": OMEGA,
            "IterNI": ITER_NI,
            "IterDIV": ITER_DIV,
        },
    }
