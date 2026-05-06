import random
from src.fitness import calculate_route_distance


def insertion_cost(route, customer, position, distance):
    """
    Calculates the additional cost of inserting a customer
    into a specific position in the route.
    """
    previous_node = route[position - 1]
    next_node = route[position]

    old_cost = distance[previous_node][next_node]
    new_cost = (
        distance[previous_node][customer]
        + distance[customer][next_node]
    )

    return new_cost - old_cost


def k_cheapest_insertion(customers, distance, k=3):
    """
    Creates one TSP route using k-cheapest insertion heuristic.
    This follows the paper's initialization idea.
    """

    unvisited = customers[:]

    # Start with one random customer
    first_customer = random.choice(unvisited)
    unvisited.remove(first_customer)

    route = [0, first_customer, 0]

    while unvisited:
        candidate_insertions = []

        for customer in unvisited:
            for position in range(1, len(route)):
                cost = insertion_cost(route, customer, position, distance)

                candidate_insertions.append({
                    "customer": customer,
                    "position": position,
                    "cost": cost
                })

        candidate_insertions.sort(key=lambda x: x["cost"])

        # Select one of the k cheapest insertions
        top_k = candidate_insertions[:min(k, len(candidate_insertions))]
        selected = random.choice(top_k)

        route.insert(selected["position"], selected["customer"])
        unvisited.remove(selected["customer"])

    return route


def initialize_population(customers, distance, population_size, k=3):
    """
    Creates initial population using k-cheapest insertion heuristic.
    """

    population = []

    for _ in range(population_size):
        route = k_cheapest_insertion(customers, distance, k)
        population.append(route)

    return population


def get_best_route(population, distance):
    return min(
        population,
        key=lambda route: calculate_route_distance(route, distance)
    )