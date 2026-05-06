import random
from copy import deepcopy
from src.drone import has_interval_interference
from src.drone import calculate_endurance_violation
from src.drone import calculate_drone_delivery_time

from src.fitness import calculate_route_distance

GRANULAR_THRESHOLD = 0.1
EDUCATION_ATTEMPTS = 20


def get_granular_candidates(base_node, candidates, distance):
    if not candidates:
        return []
    granularity = max(1, int(GRANULAR_THRESHOLD * len(distance)))
    ranked = sorted(candidates, key=lambda node: distance[base_node][node])
    return ranked[:min(granularity, len(ranked))]


def evaluate_solution(
    solution,
    distance,
    drone_endurance=None,
    penalty_coefficient=100
):
    if drone_endurance is None:
        drone_endurance = solution.get("drone_endurance", 50)
    truck_speed = solution.get("truck_speed", 40.0)
    drone_speed = solution.get("drone_speed", 40.0)
    launch_time = solution.get("launch_time", 1.0 / 60.0)
    retrieve_time = solution.get("retrieve_time", 1.0 / 60.0)

    completion_time = calculate_completion_time(
        solution,
        distance,
        truck_speed,
        drone_speed,
        launch_time,
        retrieve_time
    )

    violation = calculate_endurance_violation(
        solution,
        distance,
        drone_endurance,
        truck_speed,
        drone_speed,
        launch_time,
        retrieve_time
    )

    objective = solution.get("objective", "min_time")
    if objective == "min_cost":
        objective_value = calculate_operational_cost(
            solution,
            distance,
            truck_speed,
            drone_speed,
            launch_time,
            retrieve_time
        )
    else:
        objective_value = completion_time

    structural_violation = calculate_structural_violation(solution)
    total_violation = violation + structural_violation
    penalty = penalty_coefficient * total_violation

    solution["is_feasible"] = total_violation == 0
    solution["penalty"] = penalty
    solution["endurance_violation"] = violation
    solution["structural_violation"] = structural_violation
    solution["completion_time"] = completion_time
    solution["objective_value"] = objective_value
    solution["cost"] = objective_value + penalty

    return solution["cost"]


def calculate_completion_time(
    solution,
    distance,
    truck_speed,
    drone_speed,
    launch_time,
    retrieve_time
):
    truck_route = solution.get("truck_route", [])
    drone_deliveries = solution.get("drone_deliveries", [])

    if len(truck_route) < 2:
        return 0.0

    launch_map = {}
    rendezvous_map = {}
    for launch, drone_customer, rendezvous in drone_deliveries:
        launch_map[launch] = (launch, drone_customer, rendezvous)
        rendezvous_map[rendezvous] = (launch, drone_customer, rendezvous)

    truck_time = 0.0
    active_drone_arrival = None
    active_delivery = None

    for idx in range(len(truck_route) - 1):
        current_node = truck_route[idx]
        next_node = truck_route[idx + 1]

        if active_delivery is None and current_node in launch_map:
            launch, drone_customer, rendezvous = launch_map[current_node]
            drone_flight = (
                distance[launch][drone_customer] / drone_speed
                + distance[drone_customer][rendezvous] / drone_speed
            )
            active_drone_arrival = truck_time + launch_time + drone_flight
            active_delivery = launch_map[current_node]
            truck_time += launch_time

        truck_time += distance[current_node][next_node] / truck_speed

        if active_delivery is not None and next_node == active_delivery[2]:
            truck_time = max(truck_time, active_drone_arrival) + retrieve_time
            active_delivery = None
            active_drone_arrival = None

    return truck_time


def calculate_operational_cost(
    solution,
    distance,
    truck_speed,
    drone_speed,
    launch_time,
    retrieve_time
):
    truck_route = solution.get("truck_route", [])
    drone_deliveries = solution.get("drone_deliveries", [])

    c1 = solution.get("truck_cost_coeff", 1.0)
    c2 = solution.get("drone_cost_coeff", 1.0)
    alpha = solution.get("wait_truck_coeff", 1.0)
    beta = solution.get("wait_drone_coeff", 1.0)

    truck_distance = calculate_route_distance(truck_route, distance)
    drone_distance = sum(
        distance[launch][drone_customer] + distance[drone_customer][rendezvous]
        for launch, drone_customer, rendezvous in drone_deliveries
    )
    total_cost = c1 * truck_distance + c2 * drone_distance

    route_index = {node: idx for idx, node in enumerate(truck_route)}
    for launch, drone_customer, rendezvous in drone_deliveries:
        if launch not in route_index or rendezvous not in route_index:
            continue
        i = route_index[launch]
        k = route_index[rendezvous]
        if i >= k:
            continue
        truck_leg_time = 0.0
        for idx in range(i, k):
            truck_leg_time += distance[truck_route[idx]][truck_route[idx + 1]] / truck_speed
        drone_leg_time = (
            launch_time
            + distance[launch][drone_customer] / drone_speed
            + distance[drone_customer][rendezvous] / drone_speed
        )
        wait_truck = max(0.0, drone_leg_time - truck_leg_time)
        wait_drone = max(0.0, truck_leg_time - drone_leg_time)
        total_cost += alpha * wait_truck + beta * wait_drone

    return total_cost


def calculate_structural_violation(solution):
    """
    Penalizes structurally invalid TSP-D solutions to prevent customer loss.
    """
    violation = 0

    truck_route = solution.get("truck_route", [])
    drone_deliveries = solution.get("drone_deliveries", [])
    required_customers = [
        node for node in solution.get("giant_tour", [])
        if node != 0
    ]

    if not truck_route or truck_route[0] != 0 or truck_route[-1] != 0:
        violation += 100

    launch_indices = {}
    rendezvous_indices = {}
    if truck_route:
        for idx, node in enumerate(truck_route):
            launch_indices.setdefault(node, idx)
            rendezvous_indices[node] = idx

    truck_customers = [node for node in truck_route if node != 0]
    drone_customers = [drone_customer for _, drone_customer, _ in drone_deliveries]
    served_customers = truck_customers + drone_customers

    if required_customers:
        required_set = set(required_customers)
        served_set = set(served_customers)
        missing = required_set - served_set
        extra = served_set - required_set
        violation += len(missing) * 10
        violation += len(extra) * 10

    duplicate_count = len(served_customers) - len(set(served_customers))
    if duplicate_count > 0:
        violation += duplicate_count * 10

    for launch, drone_customer, rendezvous in drone_deliveries:
        launch_idx = launch_indices.get(launch)
        rendezvous_idx = rendezvous_indices.get(rendezvous)

        if launch_idx is None or rendezvous_idx is None or launch_idx >= rendezvous_idx:
            violation += 10

        if drone_customer in truck_customers:
            violation += 10

    return violation


def enforce_drone_eligibility(solution, distance):
    eligible = set(solution.get("drone_eligible_customers") or [])
    if not eligible:
        return solution

    route = solution["truck_route"]
    filtered_deliveries = []
    for launch, drone_customer, rendezvous in solution["drone_deliveries"]:
        if drone_customer in eligible:
            filtered_deliveries.append((launch, drone_customer, rendezvous))
        elif drone_customer not in route:
            insert_position = route.index(launch) + 1 if launch in route else len(route) - 1
            route.insert(insert_position, drone_customer)

    solution["drone_deliveries"] = filtered_deliveries
    solution["truck_distance"] = calculate_route_distance(route, distance)
    solution["number_of_drone_deliveries"] = len(filtered_deliveries)
    return solution


def is_drone_customer_eligible(solution, drone_customer):
    eligible = set(solution.get("drone_eligible_customers") or [])
    return not eligible or drone_customer in eligible


def is_drone_delivery_time_feasible(
    solution,
    launch,
    drone_customer,
    rendezvous,
    distance,
    drone_endurance,
):
    if not is_drone_customer_eligible(solution, drone_customer):
        return False
    return (
        calculate_drone_delivery_time(
            launch,
            drone_customer,
            rendezvous,
            distance,
            solution.get("drone_speed", 40.0),
            solution.get("launch_time", 1.0 / 60.0),
            solution.get("retrieve_time", 1.0 / 60.0),
        )
        <= drone_endurance
    )

def get_drone_related_nodes(solution):
    """
    Returns nodes that are related to drone deliveries:
    launch node, drone customer, and rendezvous node.
    """
    related_nodes = set()

    for launch, drone_customer, rendezvous in solution["drone_deliveries"]:
        related_nodes.add(launch)
        related_nodes.add(drone_customer)
        related_nodes.add(rendezvous)

    return related_nodes


def get_truck_only_nodes(solution):
    """
    Truck-only nodes:
    - exist in truck_route
    - are not depot
    - are not related to drone deliveries
    """
    truck_route = solution["truck_route"]
    drone_related_nodes = get_drone_related_nodes(solution)

    truck_only_nodes = []

    for node in truck_route:
        if node == 0:
            continue

        if node not in drone_related_nodes:
            truck_only_nodes.append(node)

    return truck_only_nodes

def get_consecutive_truck_only_pairs(solution):
    """
    Finds consecutive truck-only node pairs (u1, u2) in truck_route.
    """
    route = solution["truck_route"]
    truck_only_nodes = set(get_truck_only_nodes(solution))

    pairs = []

    for i in range(1, len(route) - 2):
        u1 = route[i]
        u2 = route[i + 1]

        if u1 in truck_only_nodes and u2 in truck_only_nodes:
            pairs.append((u1, u2))

    return pairs

def get_drone_launch_and_rendezvous_nodes(solution):
    """
    Returns nodes that are launch or rendezvous points of drone deliveries.
    """
    nodes = set()

    for launch, drone_customer, rendezvous in solution["drone_deliveries"]:
        nodes.add(launch)
        nodes.add(rendezvous)

    return nodes

def has_drone_interference_between(solution, i, k):  # helper fonk for n13 
    """
    Checks whether there is any drone launch or rendezvous node
    between i and k in the truck route.

    N13 condition:
    No drone launch or retrieval activity should exist between i and k.
    """

    route = solution["truck_route"]

    if i not in route or k not in route:
        return True

    i_index = route.index(i)
    k_index = route.index(k)

    if i_index >= k_index:
        return True

    drone_launch_rendezvous_nodes = get_drone_launch_and_rendezvous_nodes(solution)

    between_nodes = route[i_index + 1:k_index]

    for node in between_nodes:
        if node in drone_launch_rendezvous_nodes:
            return True

    return False



def n1_truck_only_relocation(solution, distance):

    """
    N1 from the paper:
    Truck-only relocation 1-1.

    Choose a random truck-only node u and relocate it after node v
    in the truck tour.
    """

    truck_only_nodes = get_truck_only_nodes(solution)

    if len(truck_only_nodes) < 1:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    # Choose truck-only node u
    u = random.choice(truck_only_nodes)

    # Remove u from truck route
    route.remove(u)

    # Choose node v in truck route, depot at the end excluded
    possible_v_nodes = route[:-1]

    if not possible_v_nodes:
        return solution

    granular_v_nodes = get_granular_candidates(u, possible_v_nodes, distance)
    v = random.choice(granular_v_nodes if granular_v_nodes else possible_v_nodes)
    v_index = route.index(v)

    # Insert u after v
    route.insert(v_index + 1, u)

    new_cost = evaluate_solution(new_solution, distance)

    # First-improvement / hill-climbing logic:
    # accept only if improved
    if new_cost < old_cost:
        return new_solution

    return solution

def n2_truck_only_relocation_2_1(solution, distance):
    """
    N2: Truck-only relocation 2-1.

    Choose two consecutive truck-only nodes u1, u2
    and relocate them after node v as u1, u2.
    """

    pairs = get_consecutive_truck_only_pairs(solution)

    if not pairs:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    u1, u2 = random.choice(pairs)

    # Remove u1 and u2 from route
    route.remove(u1)
    route.remove(u2)

    possible_v_nodes = [node for node in route[:-1] if node not in (u1, u2)]

    if not possible_v_nodes:
        return solution

    granular_v_nodes = get_granular_candidates(u1, possible_v_nodes, distance)
    v = random.choice(granular_v_nodes if granular_v_nodes else possible_v_nodes)
    v_index = route.index(v)

    # Insert as u1, u2
    route.insert(v_index + 1, u1)
    route.insert(v_index + 2, u2)

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n3_truck_only_relocation_2_1_reversed(solution, distance):
    """
    N3: Truck-only relocation 2-1 reversed.

    Choose two consecutive truck-only nodes u1, u2
    and relocate them after node v as u2, u1.
    """

    pairs = get_consecutive_truck_only_pairs(solution)

    if not pairs:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    u1, u2 = random.choice(pairs)

    route.remove(u1)
    route.remove(u2)

    possible_v_nodes = [node for node in route[:-1] if node not in (u1, u2)]

    if not possible_v_nodes:
        return solution

    granular_v_nodes = get_granular_candidates(u1, possible_v_nodes, distance)
    v = random.choice(granular_v_nodes if granular_v_nodes else possible_v_nodes)
    v_index = route.index(v)

    # Insert as u2, u1
    route.insert(v_index + 1, u2)
    route.insert(v_index + 2, u1)

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n4_truck_swap(solution, distance, drone_endurance=30):
    """
    N4: Truck swap 1-1.

    Paper definition:
    Choose a random node u in the truck tour,
    and swap it with another node v in the truck tour.

    After swap, drone deliveries are repaired if needed.
    """

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    if len(route) <= 4:
        return solution

    old_cost = evaluate_solution(new_solution, distance)

    # Choose two random truck nodes, excluding depots
    i = random.choice(range(1, len(route) - 1))
    u = route[i]
    candidate_indices = [idx for idx in range(1, len(route) - 1) if idx != i]
    granular_nodes = get_granular_candidates(
        u,
        [route[idx] for idx in candidate_indices],
        distance
    )
    if granular_nodes:
        granular_indices = [idx for idx in candidate_indices if route[idx] in granular_nodes]
        j = random.choice(granular_indices if granular_indices else candidate_indices)
    else:
        j = random.choice(candidate_indices)

    route[i], route[j] = route[j], route[i]

    # Repair drone deliveries after truck route change
    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n5_truck_swap_2_1(solution, distance, drone_endurance=30):
    """
    N5: Truck swap 2-1.

    Choose two consecutive nodes u1, u2 in the truck tour such that
    u2 does not have a drone launch or retrieval activity, and swap
    this pair with another node v in the truck tour.

    After the move, drone deliveries are repaired if needed.
    """

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    if len(route) <= 5:
        return solution

    old_cost = evaluate_solution(new_solution, distance)

    drone_launch_rendezvous_nodes = get_drone_launch_and_rendezvous_nodes(new_solution)

    candidate_pairs = []

    for i in range(1, len(route) - 2):
        u1 = route[i]
        u2 = route[i + 1]

        if u2 != 0 and u2 not in drone_launch_rendezvous_nodes:
            candidate_pairs.append((i, u1, u2))

    if not candidate_pairs:
        return solution

    pair_index, u1, u2 = random.choice(candidate_pairs)

    possible_v_indices = [
        idx for idx in range(1, len(route) - 1)
        if idx not in (pair_index, pair_index + 1)
    ]

    if not possible_v_indices:
        return solution

    v_index = random.choice(possible_v_indices)
    v = route[v_index]

    # Remove pair first
    pair = [u1, u2]

    # Important: remove by index carefully
    route.pop(pair_index)
    route.pop(pair_index)

    # If v was after the removed pair, its index shifted by 2
    if v_index > pair_index:
        v_index -= 2

    # Remove v
    route.pop(v_index)

    # Insert v where pair was
    route[pair_index:pair_index] = [v]

    # Insert pair where v was
    insert_pair_index = v_index

    if v_index > pair_index:
        insert_pair_index = v_index
    else:
        insert_pair_index = v_index + 1

    route[insert_pair_index:insert_pair_index] = pair

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n6_truck_swap_2_2(solution, distance, drone_endurance=30):
    """
    N6: Truck swap 2-2.

    Select two different consecutive node pairs (u1,u2) and (v1,v2)
    in the truck route, then swap the two pairs.

    After the move, drone deliveries are repaired if needed.
    """

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    if len(route) <= 6:
        return solution

    old_cost = evaluate_solution(new_solution, distance)

    # Candidate consecutive pairs, excluding depot positions
    candidate_pair_indices = []

    for i in range(1, len(route) - 2):
        # pair = route[i], route[i+1]
        if route[i] != 0 and route[i + 1] != 0:
            candidate_pair_indices.append(i)

    if len(candidate_pair_indices) < 2:
        return solution

    # Select two non-overlapping consecutive pairs
    possible_pairs = []

    for i in candidate_pair_indices:
        for j in candidate_pair_indices:
            if i >= j:
                continue

            # non-overlapping condition
            if abs(i - j) > 1:
                possible_pairs.append((i, j))

    if not possible_pairs:
        return solution

    i, j = random.choice(possible_pairs)

    pair1 = route[i:i + 2]
    pair2 = route[j:j + 2]

    # Swap pair positions
    route[i:i + 2] = pair2
    route[j:j + 2] = pair1

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n7_truck_2opt(solution, distance, drone_endurance=30):
    """
    N7: Truck 2-opt.

    Select two random pairs of consecutive nodes (u, x) and (v, y)
    in the truck tour and reconnect them as (u, v), (x, y).

    This is implemented by reversing the segment between x and v.
    """

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    if len(route) <= 5:
        return solution

    old_cost = evaluate_solution(new_solution, distance)

    # Select two edges: (u, x) and (v, y)
    # Edge index i means (route[i], route[i+1])
    possible_edges = list(range(0, len(route) - 1))

    i, j = sorted(random.sample(possible_edges, 2))

    # Avoid adjacent edges because 2-opt would be meaningless
    if abs(i - j) <= 1:
        return solution

    u = route[i]
    x = route[i + 1]
    v = route[j]
    y = route[j + 1]

    # Reconnect as (u, v), (x, y)
    # This is done by reversing the segment x ... v
    new_route = (
        route[:i + 1]
        + list(reversed(route[i + 1:j + 1]))
        + route[j + 1:]
    )

    new_solution["truck_route"] = new_route

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n9_interdrone_drone_truck_swap(solution, distance, drone_endurance=30):
    """
    N9: Interdrone delivery drone-truck swap 1-1.

    Paper definition:
    Select a random drone node d, and swap it with another node u
    in the truck tour such that u is neither d's launch node,
    rendezvous node, nor the node between its launch and rendezvous.

    After the swap, drone deliveries are repaired if needed.
    """

    if not solution["drone_deliveries"]:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    # Select one drone delivery <launch, drone_customer, rendezvous>
    launch, drone_customer, rendezvous = random.choice(
        new_solution["drone_deliveries"]
    )

    d = drone_customer

    # launch and rendezvous must exist in truck route
    if launch not in route or rendezvous not in route:
        return solution

    launch_index = route.index(launch)
    rendezvous_index = route.index(rendezvous)

    # make sure launch_index < rendezvous_index
    if launch_index > rendezvous_index:
        launch_index, rendezvous_index = rendezvous_index, launch_index

    candidate_truck_nodes = []

    for idx, node in enumerate(route):

        # depot cannot be selected
        if node == 0:
            continue

        # u cannot be launch or rendezvous node
        if node == launch or node == rendezvous:
            continue

        # u cannot be a node between launch and rendezvous
        if launch_index < idx < rendezvous_index:
            continue

        candidate_truck_nodes.append(node)

    if not candidate_truck_nodes:
        return solution

    # Select truck node u
    u = random.choice(candidate_truck_nodes)

    # Replace u in truck route with drone customer d
    u_index = route.index(u)
    route[u_index] = d

    # Update selected drone delivery:
    # previous drone customer d becomes truck node,
    # selected truck node u becomes new drone customer
    updated_drone_deliveries = []
    replaced = False

    for delivery in new_solution["drone_deliveries"]:
        l, dc, r = delivery

        if not replaced and delivery == (launch, drone_customer, rendezvous):
            updated_drone_deliveries.append((launch, u, rendezvous))
            replaced = True
        else:
            updated_drone_deliveries.append(delivery)

    new_solution["drone_deliveries"] = updated_drone_deliveries

    # Repair drone deliveries after the change
    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n10_intradrone_launch_swap(solution, distance, drone_endurance=30):
    """
    N10: Intradrone delivery drone-launch swap 1-1.

    Paper definition:
    Select a random drone tuple <i, j, k> and swap i and j.

    Before:
        i = launch node in truck route
        j = drone customer
        k = rendezvous node in truck route

    After:
        j becomes launch node in truck route
        i becomes drone customer
        k remains rendezvous
    """

    if not solution["drone_deliveries"]:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    i, j, k = random.choice(new_solution["drone_deliveries"])

    if i not in route or k not in route:
        return solution

    i_index = route.index(i)
    k_index = route.index(k)

    if i_index >= k_index:
        return solution

    # swap i and j:
    # j goes into truck route instead of i
    route[i_index] = j

    updated_drone_deliveries = []
    replaced = False

    for delivery in new_solution["drone_deliveries"]:
        if not replaced and delivery == (i, j, k):
            updated_drone_deliveries.append((j, i, k))
            replaced = True
        else:
            updated_drone_deliveries.append(delivery)

    new_solution["drone_deliveries"] = updated_drone_deliveries

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n11_intradrone_rendezvous_swap(solution, distance, drone_endurance=30):
    """
    N11: Intradrone delivery drone-rendezvous swap 1-1.

    Paper definition:
    Select a random drone tuple <i, j, k> and swap j and k.

    Before:
        i = launch node in truck route
        j = drone customer
        k = rendezvous node in truck route

    After:
        i remains launch
        k becomes drone customer
        j becomes rendezvous node in truck route
    """

    if not solution["drone_deliveries"]:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    # Select drone delivery <i, j, k>
    i, j, k = random.choice(new_solution["drone_deliveries"])

    # i and k must be in truck route
    if i not in route or k not in route:
        return solution

    i_index = route.index(i)
    k_index = route.index(k)

    # launch must be before rendezvous
    if i_index >= k_index:
        return solution

    # Replace rendezvous node k with drone customer j in truck route
    route[k_index] = j

    # Update drone delivery: <i, k, j>
    updated_drone_deliveries = []
    replaced = False

    for delivery in new_solution["drone_deliveries"]:
        if not replaced and delivery == (i, j, k):
            updated_drone_deliveries.append((i, k, j))
            replaced = True
        else:
            updated_drone_deliveries.append(delivery)

    new_solution["drone_deliveries"] = updated_drone_deliveries

    # Repair if infeasible
    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n12_intradrone_launch_rendezvous_swap(solution, distance, drone_endurance=30):
    """
    N12: Intradrone delivery launch-rendezvous swap 1-1.

    Paper definition:
    Select a random drone tuple <i, j, k> and swap i and k.

    """

    if not solution["drone_deliveries"]:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    i, j, k = random.choice(new_solution["drone_deliveries"])

    if i not in route or k not in route:
        return solution

    i_index = route.index(i)
    k_index = route.index(k)

    # Swap launch and rendezvous in the truck route
    route[i_index], route[k_index] = route[k_index], route[i_index]

    updated_drone_deliveries = []
    replaced = False

    for delivery in new_solution["drone_deliveries"]:
        if not replaced and delivery == (i, j, k):
            updated_drone_deliveries.append((k, j, i))
            replaced = True
        else:
            updated_drone_deliveries.append(delivery)

    new_solution["drone_deliveries"] = updated_drone_deliveries

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n13_drone_insertion(solution, distance, drone_endurance=30):
    """
    N13: Drone insertion.

    Paper definition:
    Select a random node j such that j is either:
    - a truck-only node
    - or a node in between a drone delivery

    Then choose two nodes i and k in the truck tour where i is before k,
    and create a new drone delivery <i, j, k>.

    The move is valid only when no drone launch or retrieval activity
    exists between i and k.
    """

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    candidate_j_nodes = []

    # Case 1: j is truck-only node
    candidate_j_nodes.extend(get_truck_only_nodes(new_solution))

    # Case 2: j is a current drone customer
    for launch, drone_customer, rendezvous in new_solution["drone_deliveries"]:
        candidate_j_nodes.append(drone_customer)

    eligible = set(new_solution.get("drone_eligible_customers") or [])
    if eligible:
        candidate_j_nodes = [node for node in candidate_j_nodes if node in eligible]

    if not candidate_j_nodes:
        return solution

    j = random.choice(candidate_j_nodes)

    # If j is already a drone customer, remove its old drone delivery first
    updated_drone_deliveries = []

    for delivery in new_solution["drone_deliveries"]:
        launch, drone_customer, rendezvous = delivery

        if drone_customer == j:
            # remove old drone delivery
            continue

        updated_drone_deliveries.append(delivery)

    new_solution["drone_deliveries"] = updated_drone_deliveries

    # If j is in truck route, remove it from truck route
    if j in route:
        route.remove(j)

    drone_speed = new_solution.get("drone_speed", 40.0)
    launch_time = new_solution.get("launch_time", 1.0 / 60.0)
    retrieve_time = new_solution.get("retrieve_time", 1.0 / 60.0)

    # Choose i and k from truck route, i before k
    possible_pairs = []

    for i_index in range(0, len(route) - 1):
        for k_index in range(i_index + 1, len(route)):
            i = route[i_index]
            k = route[k_index]

            if i == k:
                continue

            # no launch/retrieval between i and k
            if has_drone_interference_between(new_solution, i, k):
                continue

            if is_drone_delivery_time_feasible(
                new_solution, i, j, k, distance, drone_endurance
            ):
                possible_pairs.append((i, k))

    if not possible_pairs:
        return solution

    i, k = random.choice(possible_pairs)

    # Create new drone delivery
    new_solution["drone_deliveries"].append((i, j, k))

    # Repair just in case
    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n14_drone_remove(solution, distance, drone_endurance=30):
    """
    N14: Drone remove.

    Paper definition:
    Select a random drone node j, remove the associated drone delivery,
    and reinsert j between two consecutive nodes i and k in the truck tour.
    """

    if not solution["drone_deliveries"]:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    # Select a random drone delivery <launch, j, rendezvous>
    selected_delivery = random.choice(new_solution["drone_deliveries"])
    launch, j, rendezvous = selected_delivery

    # Remove associated drone delivery
    new_solution["drone_deliveries"].remove(selected_delivery)

    # Choose two consecutive nodes i and k in the truck route
    possible_positions = []

    for index in range(len(route) - 1):
        i = route[index]
        k = route[index + 1]

        # j should not already be in truck route
        if j in route:
            continue

        possible_positions.append(index + 1)

    if not possible_positions:
        return solution

    insert_position = random.choice(possible_positions)

    # Insert j between i and k
    route.insert(insert_position, j)

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance,
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n15_drone_swap_1_1(solution, distance, drone_endurance=30):
    """
    N15: Drone swap 1-1.

    Paper definition:
    Select two random drone deliveries <i1, j1, k1> and <i2, j2, k2>,
    then swap j1 and j2.

    New deliveries:
    <i1, j2, k1>
    <i2, j1, k2>
    """

    if len(solution["drone_deliveries"]) < 2:
        return solution

    new_solution = deepcopy(solution)

    old_cost = evaluate_solution(new_solution, distance)

    delivery1, delivery2 = random.sample(new_solution["drone_deliveries"], 2)

    i1, j1, k1 = delivery1
    i2, j2, k2 = delivery2

    new_delivery1 = (i1, j2, k1)
    new_delivery2 = (i2, j1, k2)

    if not is_drone_delivery_time_feasible(
        new_solution, i1, j2, k1, distance, drone_endurance
    ):
        return solution
    if not is_drone_delivery_time_feasible(
        new_solution, i2, j1, k2, distance, drone_endurance
    ):
        return solution

    updated_drone_deliveries = []

    for delivery in new_solution["drone_deliveries"]:
        if delivery == delivery1:
            updated_drone_deliveries.append(new_delivery1)
        elif delivery == delivery2:
            updated_drone_deliveries.append(new_delivery2)
        else:
            updated_drone_deliveries.append(delivery)

    new_solution["drone_deliveries"] = updated_drone_deliveries

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def n16_drone_relocation_1_1(solution, distance, drone_endurance=30):
    """
    N16: Drone relocation 1-1.

    Paper definition:
    Select a random drone delivery <i, j, k>,
    and choose a new launch i' and rendezvous node k'
    for the same drone customer j.

    New delivery:
    <i', j, k'>
    """

    if not solution["drone_deliveries"]:
        return solution

    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    old_cost = evaluate_solution(new_solution, distance)

    # Select one existing drone delivery <i, j, k>
    old_delivery = random.choice(new_solution["drone_deliveries"])
    old_launch, drone_customer, old_rendezvous = old_delivery

    # Temporarily remove old delivery
    temp_deliveries = [
        delivery for delivery in new_solution["drone_deliveries"]
        if delivery != old_delivery
    ]

    possible_new_deliveries = []

    for launch_index in range(0, len(route) - 1):
        for rendezvous_index in range(launch_index + 1, len(route)):

            new_launch = route[launch_index]
            new_rendezvous = route[rendezvous_index]

            if new_launch == new_rendezvous:
                continue

            # avoid same delivery
            if (new_launch, drone_customer, new_rendezvous) == old_delivery:
                continue

            if not is_drone_delivery_time_feasible(
                new_solution,
                new_launch,
                drone_customer,
                new_rendezvous,
                distance,
                drone_endurance,
            ):
                continue

            # no interval interference with other existing drone deliveries
            if has_interval_interference(
                truck_route=route,
                drone_deliveries=temp_deliveries,
                new_launch=new_launch,
                new_rendezvous=new_rendezvous
            ):
                continue

            possible_new_deliveries.append(
                (new_launch, drone_customer, new_rendezvous)
            )

    if not possible_new_deliveries:
        return solution

    new_delivery = random.choice(possible_new_deliveries)

    new_solution["drone_deliveries"] = temp_deliveries
    new_solution["drone_deliveries"].append(new_delivery)

    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution

def apply_local_search_operator(
    solution,
    operator_name,
    distance,
    drone_endurance=30,
    drone_eligible_customers=None,
):
    """
    Applies selected local search operator.
    """

    operator_map = {
        "N1_truck_relocation": lambda s: n1_truck_only_relocation(s, distance),
        "N2_truck_relocation_2_1": lambda s: n2_truck_only_relocation_2_1(s, distance),
        "N3_truck_relocation_2_1_reversed": lambda s: n3_truck_only_relocation_2_1_reversed(s, distance),
        "N4_truck_swap": lambda s: n4_truck_swap(s, distance, drone_endurance),
        "N5_truck_swap_2_1": lambda s: n5_truck_swap_2_1(s, distance, drone_endurance),
        "N6_truck_swap_2_2": lambda s: n6_truck_swap_2_2(s, distance, drone_endurance),
        "N7_truck_2opt": lambda s: n7_truck_2opt(s, distance, drone_endurance),
        "N8_truck_2opt_alternative": lambda s: n8_truck_2opt_alternative(s, distance, drone_endurance),
        "N9_drone_truck_swap": lambda s: n9_interdrone_drone_truck_swap(s, distance, drone_endurance),
        "N10_intradrone_launch_swap": lambda s: n10_intradrone_launch_swap(s, distance, drone_endurance),
        "N11_intradrone_rendezvous_swap": lambda s: n11_intradrone_rendezvous_swap(s, distance, drone_endurance),
        "N12_intradrone_launch_rendezvous_swap": lambda s: n12_intradrone_launch_rendezvous_swap(s, distance, drone_endurance),
        "N13_drone_insertion": lambda s: n13_drone_insertion(s, distance, drone_endurance),
        "N14_drone_remove": lambda s: n14_drone_remove(s, distance, drone_endurance),
        "N15_drone_swap_1_1": lambda s: n15_drone_swap_1_1(s, distance, drone_endurance),
        "N16_drone_relocation_1_1": lambda s: n16_drone_relocation_1_1(s, distance, drone_endurance),
    }
    move = operator_map.get(operator_name)
    if move is None:
        return solution

    if drone_eligible_customers is not None:
        solution["drone_eligible_customers"] = list(drone_eligible_customers)

    best_solution = solution
    best_cost = evaluate_solution(best_solution, distance)
    for _ in range(EDUCATION_ATTEMPTS):
        candidate = move(deepcopy(best_solution))
        if drone_eligible_customers is not None:
            candidate["drone_eligible_customers"] = list(drone_eligible_customers)
        candidate = enforce_drone_eligibility(candidate, distance)
        candidate_cost = evaluate_solution(candidate, distance)
        if candidate_cost < best_cost:
            return candidate
    return best_solution

def repair_drone_deliveries_after_truck_change(solution, distance, drone_endurance=30):
    """
    Repairs drone deliveries after truck route changes.

    If a drone delivery becomes invalid after a truck-route operator:
    - launch must appear before rendezvous in truck route
    - drone trip must satisfy endurance
    Otherwise, the drone customer is inserted back into the truck route.
    """

    route = solution["truck_route"]
    repaired_drone_deliveries = []
    eligible = set(solution.get("drone_eligible_customers") or [])
    drone_speed = solution.get("drone_speed", 40.0)
    launch_time = solution.get("launch_time", 1.0 / 60.0)
    retrieve_time = solution.get("retrieve_time", 1.0 / 60.0)

    for launch, drone_customer, rendezvous in solution["drone_deliveries"]:

        valid = True

        # launch and rendezvous must exist in truck route
        if launch not in route or rendezvous not in route:
            valid = False
        else:
            launch_index = route.index(launch)
            rendezvous_index = route.index(rendezvous)

            # launch must be before rendezvous
            if launch_index >= rendezvous_index:
                valid = False

        # time-based endurance check
        if valid:
            drone_time = calculate_drone_delivery_time(
                launch,
                drone_customer,
                rendezvous,
                distance,
                drone_speed,
                launch_time,
                retrieve_time,
            )

            if drone_time > drone_endurance:
                valid = False

        if valid and eligible and drone_customer not in eligible:
            valid = False

        if valid:
            repaired_drone_deliveries.append(
                (launch, drone_customer, rendezvous)
            )
        else:
            # repair: put drone customer back into truck route
            if drone_customer not in route:
                if launch in route:
                    insert_position = route.index(launch) + 1
                else:
                    insert_position = len(route) - 1

                route.insert(insert_position, drone_customer)

    solution["drone_deliveries"] = repaired_drone_deliveries
    solution["truck_distance"] = calculate_route_distance(route, distance)
    solution["number_of_drone_deliveries"] = len(repaired_drone_deliveries)

    return solution





def n8_truck_2opt_alternative(solution, distance, drone_endurance=30):
    """
    N8: Truck 2-opt alternative.

    Select two random pairs of consecutive nodes (u, x) and (v, y)
    in the truck tour and reconnect them as (u, y), (x, v).
    """
    new_solution = deepcopy(solution)
    route = new_solution["truck_route"]

    if len(route) <= 5:
        return solution

    old_cost = evaluate_solution(new_solution, distance)
    possible_edges = list(range(0, len(route) - 1))
    i, j = sorted(random.sample(possible_edges, 2))

    if abs(i - j) <= 1 or j + 1 >= len(route):
        return solution

    new_route = route[:i + 1] + route[j + 1:] + route[i + 1:j + 1]

    if new_route[0] != 0 or new_route[-1] != 0:
        return solution

    new_solution["truck_route"] = new_route
    new_solution = repair_drone_deliveries_after_truck_change(
        solution=new_solution,
        distance=distance,
        drone_endurance=drone_endurance
    )

    new_cost = evaluate_solution(new_solution, distance)

    if new_cost < old_cost:
        return new_solution

    return solution
