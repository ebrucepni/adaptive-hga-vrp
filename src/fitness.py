def calculate_route_distance(route, distance):
    total_distance = 0

    for i in range(len(route) - 1):
        current_node = route[i]
        next_node = route[i + 1]
        total_distance += distance[current_node][next_node]

    return total_distance

