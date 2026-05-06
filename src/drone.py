import random

from src.fitness import calculate_route_distance


def calculate_drone_delivery_time(
    launch,
    drone_customer,
    rendezvous,
    distance,
    drone_speed=40.0,
    launch_time=1.0 / 60.0,
    retrieve_time=1.0 / 60.0,
):
    return (
        launch_time
        + distance[launch][drone_customer] / drone_speed
        + distance[drone_customer][rendezvous] / drone_speed
        + retrieve_time
    )


def is_drone_delivery_feasible(
    launch,
    drone_customer,
    rendezvous,
    distance,
    drone_endurance,
    drone_speed=40.0,
    launch_time=1.0 / 60.0,
    retrieve_time=1.0 / 60.0,
):
    """
    Checks whether drone can fly:
    launch -> drone_customer -> rendezvous
    within endurance limit.
    """

    drone_time = calculate_drone_delivery_time(
        launch,
        drone_customer,
        rendezvous,
        distance,
        drone_speed,
        launch_time,
        retrieve_time,
    )
    return drone_time <= drone_endurance

def has_interval_interference(truck_route, drone_deliveries, new_launch, new_rendezvous): # split helper func.
    """
    Checks whether the new drone delivery interval overlaps with
    any existing drone delivery interval.

    A truck cannot launch another drone before the previous drone
    has returned to its rendezvous point.
    """

    if new_launch not in truck_route or new_rendezvous not in truck_route:
        return True

    new_start = truck_route.index(new_launch)
    new_end = truck_route.index(new_rendezvous)

    if new_start >= new_end:
        return True

    for launch, drone_customer, rendezvous in drone_deliveries:
        if launch not in truck_route or rendezvous not in truck_route:
            return True

        existing_start = truck_route.index(launch)
        existing_end = truck_route.index(rendezvous)

        if existing_start >= existing_end:
            return True

        # overlap check
        if not (new_end <= existing_start or new_start >= existing_end):
            return True

    return False

def split_route_to_tspd_solution(
    route,
    distance,
    drone_endurance=80,
    truck_speed=40.0,
    drone_speed=40.0,
    launch_time=1.0 / 60.0,
    retrieve_time=1.0 / 60.0,
    drone_eligible_customers=None,
):
    """
    Controlled split procedure.

    Rules:
    - Each customer can be served only once.
    - A node used as launch/rendezvous cannot later become a drone customer.
    - A drone customer is removed from the truck route.
    - Existing drone deliveries must remain valid.
    """

    # Polynomial split on giant-tour order.
    # DP state f[k]: best completion-time cost for prefix ending at route[k].
    # Transition (i -> k), i < k:
    # - truck-only: all nodes i+1..k served by truck
    # - one-drone: choose one j in (i, k) served by drone, others by truck
    n = len(route)
    eligible = set(drone_eligible_customers or [])
    if not eligible:
        eligible = {node for node in route if node != 0}

    # Prefix distances on original giant tour arcs for O(1) segment distance.
    prefix_distance = [0.0] * n
    for idx in range(1, n):
        prefix_distance[idx] = (
            prefix_distance[idx - 1]
            + distance[route[idx - 1]][route[idx]]
        )

    def truck_segment_time(i, k):
        segment_distance = prefix_distance[k] - prefix_distance[i]
        return segment_distance / truck_speed

    def truck_segment_time_skip_one(i, k, j):
        # Truck follows giant-tour order from i to k but skips j.
        original = prefix_distance[k] - prefix_distance[i]
        prev_node = route[j - 1]
        node_j = route[j]
        next_node = route[j + 1]
        adjusted = (
            original
            - distance[prev_node][node_j]
            - distance[node_j][next_node]
            + distance[prev_node][next_node]
        )
        return adjusted / truck_speed

    best_cost = [float("inf")] * n
    predecessor = [None] * n
    chosen_drone_index = [None] * n
    best_cost[0] = 0.0

    for i in range(n - 1):
        if best_cost[i] == float("inf"):
            continue

        for k in range(i + 1, n):
            launch = route[i]
            rendezvous = route[k]

            # Option A: truck-only segment i..k
            segment_truck_time = truck_segment_time(i, k)
            candidate_cost = best_cost[i] + segment_truck_time
            if candidate_cost < best_cost[k]:
                best_cost[k] = candidate_cost
                predecessor[k] = i
                chosen_drone_index[k] = None

            # Option B: one drone customer j in (i, k)
            for j in range(i + 1, k):
                drone_customer = route[j]
                if drone_customer == 0 or drone_customer not in eligible:
                    continue

                truck_time_with_skip = truck_segment_time_skip_one(i, k, j)
                drone_time = (
                    launch_time
                    + distance[launch][drone_customer] / drone_speed
                    + distance[drone_customer][rendezvous] / drone_speed
                    + retrieve_time
                )

                # Paper-aligned endurance checks.
                if drone_time > drone_endurance:
                    continue
                if launch != 0 and (truck_time_with_skip + retrieve_time) > drone_endurance:
                    continue

                # Synchronization-aware segment completion time.
                segment_cost = max(
                    truck_time_with_skip + launch_time,
                    drone_time,
                )
                candidate_cost = best_cost[i] + segment_cost
                if candidate_cost < best_cost[k]:
                    best_cost[k] = candidate_cost
                    predecessor[k] = i
                    chosen_drone_index[k] = j

    if best_cost[n - 1] == float("inf"):
        truck_route = route[:]
        drone_deliveries = []
        feasible = False
    else:
        segments = []
        idx = n - 1
        while idx != 0:
            start_idx = predecessor[idx]
            segments.append((start_idx, idx, chosen_drone_index[idx]))
            idx = start_idx

        segments.reverse()
        truck_route = [route[0]]
        drone_deliveries = []
        for start_idx, end_idx, drone_idx in segments:
            for node_idx in range(start_idx + 1, end_idx + 1):
                if drone_idx is not None and node_idx == drone_idx:
                    continue
                truck_route.append(route[node_idx])
            if drone_idx is not None:
                drone_deliveries.append(
                    (route[start_idx], route[drone_idx], route[end_idx])
                )
        feasible = True

    # Keep fallback safety in case of numerical/pathological issues.
    if not truck_route:
        truck_route = route[:]
        drone_deliveries = []
        feasible = False

    solution = {
        "giant_tour": route,
        "truck_route": truck_route,
        "drone_deliveries": drone_deliveries,
        "truck_distance": calculate_route_distance(truck_route, distance),
        "number_of_drone_deliveries": len(drone_deliveries),
        "is_feasible": feasible,
        "drone_endurance": drone_endurance,
        "truck_speed": truck_speed,
        "drone_speed": drone_speed,
        "launch_time": launch_time,
        "retrieve_time": retrieve_time,
        "drone_eligible_customers": sorted(eligible),
    }

    return solution

def restore_giant_tour(solution):
    """
    Restores a valid TSP giant tour from TSP-D solution.

    Guarantees:
    - all customers appear exactly once
    - no duplicates
    - depot at start/end
    """

    truck_route = solution["truck_route"]
    drone_deliveries = solution["drone_deliveries"]

    previous_giant_tour = solution.get("giant_tour", [])
    reference_customers = [node for node in previous_giant_tour if node != 0]

    if not reference_customers:
        reference_customers = [
            node for node in truck_route
            if node != 0
        ] + [
            drone_customer for _, drone_customer, _
            in drone_deliveries
        ]

    candidate_order = [node for node in truck_route if node != 0]
    # Paper-aligned behavior: reinsert each drone customer randomly
    # between launch and rendezvous positions in the restored giant tour.
    for launch, drone_customer, rendezvous in drone_deliveries:
        if launch not in candidate_order:
            candidate_order.insert(0, launch)
        if rendezvous not in candidate_order:
            candidate_order.append(rendezvous)
        launch_idx = candidate_order.index(launch)
        rendezvous_idx = candidate_order.index(rendezvous)
        if launch_idx >= rendezvous_idx:
            continue
        insert_idx = random.randint(launch_idx + 1, rendezvous_idx)
        if drone_customer not in candidate_order:
            candidate_order.insert(insert_idx, drone_customer)

    seen = set()
    ordered_customers = []

    for node in candidate_order:
        if node != 0 and node in reference_customers and node not in seen:
            ordered_customers.append(node)
            seen.add(node)

    for node in reference_customers:
        if node not in seen:
            ordered_customers.append(node)
            seen.add(node)

    clean_route = [0] + ordered_customers + [0]

    return {
        "giant_tour": clean_route,
        "truck_route": solution["truck_route"],
        "drone_deliveries": solution["drone_deliveries"]
    }

def truck_time_between_nodes(truck_route, start, end, distance, truck_speed):
    if start not in truck_route or end not in truck_route:
        return float("inf")

    start_idx = truck_route.index(start)
    end_idx = truck_route.index(end)
    if start_idx >= end_idx:
        return float("inf")

    total = 0.0
    for idx in range(start_idx, end_idx):
        total += distance[truck_route[idx]][truck_route[idx + 1]] / truck_speed
    return total


def calculate_endurance_violation(
    solution,
    distance,
    drone_endurance,
    truck_speed=40.0,
    drone_speed=40.0,
    launch_time=1.0 / 60.0,
    retrieve_time=1.0 / 60.0
):
    violation = 0

    truck_route = solution.get("truck_route", [])
    for launch, drone_customer, rendezvous in solution["drone_deliveries"]:
        drone_trip_time = (
            distance[launch][drone_customer] / drone_speed
            + distance[drone_customer][rendezvous] / drone_speed
            + retrieve_time
        )

        truck_leg_time = truck_time_between_nodes(
            truck_route,
            launch,
            rendezvous,
            distance,
            truck_speed
        )
        if launch != 0:
            truck_leg_time += retrieve_time

        drone_excess = max(0.0, drone_trip_time - drone_endurance)
        truck_excess = max(0.0, truck_leg_time - drone_endurance)
        violation += max(drone_excess, truck_excess)

    return violation


def is_solution_feasible(solution, distance, drone_endurance):
    return calculate_endurance_violation(
        solution,
        distance,
        drone_endurance,
        solution.get("truck_speed", 40.0),
        solution.get("drone_speed", 40.0),
        solution.get("launch_time", 1.0 / 60.0),
        solution.get("retrieve_time", 1.0 / 60.0),
    ) == 0


def repair_infeasible_solution(solution, distance, drone_endurance):
    """
    Repair mechanism:
    If a drone delivery violates endurance, remove it and insert
    the drone customer back into the truck route.
    """

    truck_route = solution["truck_route"]
    repaired_deliveries = []
    drone_speed = solution.get("drone_speed", 40.0)
    launch_time = solution.get("launch_time", 1.0 / 60.0)
    retrieve_time = solution.get("retrieve_time", 1.0 / 60.0)
    eligible = set(solution.get("drone_eligible_customers") or [])

    for launch, drone_customer, rendezvous in solution["drone_deliveries"]:
        drone_time = calculate_drone_delivery_time(
            launch,
            drone_customer,
            rendezvous,
            distance,
            drone_speed,
            launch_time,
            retrieve_time,
        )

        if drone_time <= drone_endurance and (
            not eligible or drone_customer in eligible
        ):
            repaired_deliveries.append((launch, drone_customer, rendezvous))
        else:
            if drone_customer not in truck_route:
                if launch in truck_route:
                    insert_position = truck_route.index(launch) + 1
                else:
                    insert_position = len(truck_route) - 1

                truck_route.insert(insert_position, drone_customer)

    solution["drone_deliveries"] = repaired_deliveries
    solution["truck_distance"] = calculate_route_distance(truck_route, distance)
    solution["number_of_drone_deliveries"] = len(repaired_deliveries)

    return solution
