import random

from src.drone import (
    split_route_to_tspd_solution,
    restore_giant_tour,
    repair_infeasible_solution,
    is_solution_feasible,
)
from src.local_search import evaluate_solution, apply_local_search_operator
from src.adaptive_operator import select_operator_adaptively, update_operator_score


def create_individual(
    route,
    distance,
    drone_endurance,
    truck_speed,
    drone_speed,
    launch_time,
    retrieve_time,
    objective="min_time",
    truck_cost_coeff=1.0,
    drone_cost_coeff=1.0,
    wait_truck_coeff=1.0,
    wait_drone_coeff=1.0,
    penalty_coefficient=100,
    drone_eligible_customers=None,
):
    solution = split_route_to_tspd_solution(
        route=route,
        distance=distance,
        drone_endurance=drone_endurance,
        truck_speed=truck_speed,
        drone_speed=drone_speed,
        launch_time=launch_time,
        retrieve_time=retrieve_time,
        drone_eligible_customers=drone_eligible_customers,
    )
    solution["drone_endurance"] = drone_endurance
    solution["truck_speed"] = truck_speed
    solution["drone_speed"] = drone_speed
    solution["launch_time"] = launch_time
    solution["retrieve_time"] = retrieve_time
    solution["objective"] = objective
    solution["truck_cost_coeff"] = truck_cost_coeff
    solution["drone_cost_coeff"] = drone_cost_coeff
    solution["wait_truck_coeff"] = wait_truck_coeff
    solution["wait_drone_coeff"] = wait_drone_coeff
    solution["drone_eligible_customers"] = list(drone_eligible_customers or [])

    cost = evaluate_solution(solution, distance, drone_endurance, penalty_coefficient)

    return {
        "route": solution["giant_tour"],
        "solution": solution,
        "cost": cost,
    }


def attach_solution_parameters(
    solution,
    drone_endurance,
    truck_speed,
    drone_speed,
    launch_time,
    retrieve_time,
    objective,
    truck_cost_coeff,
    drone_cost_coeff,
    wait_truck_coeff,
    wait_drone_coeff,
    drone_eligible_customers,
):
    solution["drone_endurance"] = drone_endurance
    solution["truck_speed"] = truck_speed
    solution["drone_speed"] = drone_speed
    solution["launch_time"] = launch_time
    solution["retrieve_time"] = retrieve_time
    solution["objective"] = objective
    solution["truck_cost_coeff"] = truck_cost_coeff
    solution["drone_cost_coeff"] = drone_cost_coeff
    solution["wait_truck_coeff"] = wait_truck_coeff
    solution["wait_drone_coeff"] = wait_drone_coeff
    solution["drone_eligible_customers"] = list(drone_eligible_customers or [])
    return solution


def normalized_hamming_distance(route_a, route_b):
    if not route_a or not route_b:
        return 1.0

    n = min(len(route_a), len(route_b))
    if n == 0:
        return 1.0

    diff = sum(1 for i in range(n) if route_a[i] != route_b[i])
    return diff / n


def update_biased_fitness(population, nb_elite=6, nclose_ratio=0.2):
    if not population:
        return

    sorted_by_cost = sorted(population, key=lambda ind: ind["cost"])
    for rank, individual in enumerate(sorted_by_cost, start=1):
        individual["cost_rank"] = rank

    nclose = max(1, int(nclose_ratio * len(population)))
    for individual in population:
        distances = []
        for other in population:
            if other is individual:
                continue
            distances.append(
                normalized_hamming_distance(individual["route"], other["route"])
            )
        distances.sort()
        individual["diversity"] = (
            sum(distances[:nclose]) / min(nclose, len(distances))
            if distances else 0.0
        )

    sorted_by_div = sorted(population, key=lambda ind: ind["diversity"], reverse=True)
    for rank, individual in enumerate(sorted_by_div, start=1):
        individual["diversity_rank"] = rank

    n_ind = len(population)
    scale = max(0.0, 1.0 - (nb_elite / max(1, n_ind)))
    for individual in population:
        individual["biased_fitness"] = (
            individual["cost_rank"] + scale * individual["diversity_rank"]
        )


def tournament_selection(population, tournament_size=2):
    candidates = random.sample(population, min(tournament_size, len(population)))
    return min(
        candidates,
        key=lambda individual: individual.get("biased_fitness", individual["cost"]),
    )


def dx_crossover(parent1, parent2):
    p1_route = parent1["route"]
    p2_route = parent2["route"]
    p1_solution = parent1["solution"]

    tsp1 = p1_route[1:-1]
    tsp2 = p2_route[1:-1]
    child = [None] * len(tsp1)

    r = random.random()
    if r <= 0.5:
        source_nodes = [node for node in p1_solution["truck_route"] if node != 0]
    else:
        source_nodes = [drone_customer for _, drone_customer, _ in p1_solution["drone_deliveries"]]

    if len(source_nodes) < 2:
        source_nodes = [node for node in p1_solution["truck_route"] if node != 0]

    if len(source_nodes) >= 2:
        a, b = sorted(random.sample(range(len(source_nodes)), 2))
        selected_nodes = source_nodes[a:b + 1]
    else:
        selected_nodes = source_nodes

    for node in selected_nodes:
        if node in tsp1:
            child[tsp1.index(node)] = node

    remaining_nodes = [node for node in tsp2 if node not in child]
    if len(remaining_nodes) < child.count(None):
        for node in tsp1:
            if node not in child and node not in remaining_nodes:
                remaining_nodes.append(node)

    index = 0
    for i in range(len(child)):
        if child[i] is None:
            child[i] = remaining_nodes[index]
            index += 1

    return [0] + child + [0]


def create_offspring_ahga(
    complete_population,
    distance,
    operator_scores,
    drone_endurance,
    truck_speed,
    drone_speed,
    launch_time,
    retrieve_time,
    objective="min_time",
    truck_cost_coeff=1.0,
    drone_cost_coeff=1.0,
    wait_truck_coeff=1.0,
    wait_drone_coeff=1.0,
    penalty_coefficient=100,
    repair_probability=0.5,
    drone_eligible_customers=None,
):
    parent1 = tournament_selection(complete_population)
    parent2 = tournament_selection(complete_population)

    child_route = dx_crossover(parent1, parent2)
    child_solution = split_route_to_tspd_solution(
        route=child_route,
        distance=distance,
        drone_endurance=drone_endurance,
        truck_speed=truck_speed,
        drone_speed=drone_speed,
        launch_time=launch_time,
        retrieve_time=retrieve_time,
        drone_eligible_customers=drone_eligible_customers,
    )
    child_solution = attach_solution_parameters(
        child_solution,
        drone_endurance,
        truck_speed,
        drone_speed,
        launch_time,
        retrieve_time,
        objective,
        truck_cost_coeff,
        drone_cost_coeff,
        wait_truck_coeff,
        wait_drone_coeff,
        drone_eligible_customers,
    )

    old_cost = evaluate_solution(child_solution, distance, drone_endurance, penalty_coefficient)

    selected_operator = select_operator_adaptively(operator_scores)
    improved_solution = apply_local_search_operator(
        solution=child_solution,
        operator_name=selected_operator,
        distance=distance,
        drone_endurance=drone_endurance,
        drone_eligible_customers=drone_eligible_customers,
    )

    repaired_individual = None
    if not is_solution_feasible(improved_solution, distance, drone_endurance):
        if random.random() < repair_probability:
            repaired_solution = repair_infeasible_solution(
                {
                    "giant_tour": improved_solution["giant_tour"][:],
                    "truck_route": improved_solution["truck_route"][:],
                    "drone_deliveries": improved_solution["drone_deliveries"][:],
                    "drone_endurance": drone_endurance,
                    "truck_speed": truck_speed,
                    "drone_speed": drone_speed,
                    "launch_time": launch_time,
                    "retrieve_time": retrieve_time,
                    "objective": objective,
                    "truck_cost_coeff": truck_cost_coeff,
                    "drone_cost_coeff": drone_cost_coeff,
                    "wait_truck_coeff": wait_truck_coeff,
                    "wait_drone_coeff": wait_drone_coeff,
                    "drone_eligible_customers": list(drone_eligible_customers or []),
                },
                distance,
                drone_endurance,
            )
            repaired_solution = restore_giant_tour(repaired_solution)
            repaired_solution = attach_solution_parameters(
                repaired_solution,
                drone_endurance,
                truck_speed,
                drone_speed,
                launch_time,
                retrieve_time,
                objective,
                truck_cost_coeff,
                drone_cost_coeff,
                wait_truck_coeff,
                wait_drone_coeff,
                drone_eligible_customers,
            )
            repaired_cost = evaluate_solution(
                repaired_solution,
                distance,
                drone_endurance,
                penalty_coefficient,
            )
            repaired_individual = {
                "route": repaired_solution["giant_tour"],
                "solution": repaired_solution,
                "cost": repaired_cost,
            }

    restored_solution = restore_giant_tour(improved_solution)
    improved_solution["giant_tour"] = restored_solution["giant_tour"]
    improved_solution = attach_solution_parameters(
        improved_solution,
        drone_endurance,
        truck_speed,
        drone_speed,
        launch_time,
        retrieve_time,
        objective,
        truck_cost_coeff,
        drone_cost_coeff,
        wait_truck_coeff,
        wait_drone_coeff,
        drone_eligible_customers,
    )
    new_cost = evaluate_solution(
        improved_solution,
        distance,
        drone_endurance,
        penalty_coefficient,
    )
    child_individual = {
        "route": improved_solution["giant_tour"],
        "solution": improved_solution,
        "cost": new_cost,
    }

    score_candidate = repaired_individual or child_individual
    operator_scores = update_operator_score(
        operator_scores=operator_scores,
        selected_operator=selected_operator,
        improved=score_candidate["cost"] < old_cost,
    )

    return child_individual, repaired_individual, operator_scores


def remove_clones(population):
    unique = {}
    for individual in sorted(population, key=lambda ind: ind["cost"]):
        route = tuple(individual["route"])
        reverse_route = tuple(reversed(individual["route"]))
        signature = min(route, reverse_route)
        if signature not in unique:
            unique[signature] = individual
    return list(unique.values())


def select_survivors(population, target_size, nb_elite=6):
    if len(population) <= target_size:
        return population

    population = remove_clones(population)
    update_biased_fitness(population, nb_elite=nb_elite)
    if len(population) <= target_size:
        return population

    return sorted(
        population,
        key=lambda ind: ind.get("biased_fitness", float("inf")),
    )[:target_size]


def update_penalty_coefficient(
    feasible_population,
    infeasible_population,
    penalty_coefficient,
    target_feasible_ratio=0.3,
    increase_factor=1.2,
    decrease_factor=0.85,
    min_penalty=10,
    max_penalty=10000,
):
    total = len(feasible_population) + len(infeasible_population)
    if total == 0:
        return penalty_coefficient

    feasible_ratio = len(feasible_population) / total
    if feasible_ratio < target_feasible_ratio - 0.05:
        penalty_coefficient *= increase_factor
    elif feasible_ratio > target_feasible_ratio + 0.05:
        penalty_coefficient *= decrease_factor

    return max(min_penalty, min(max_penalty, penalty_coefficient))
