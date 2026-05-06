from pathlib import Path


def resolve_benchmark_path(file_path):
    path = Path(file_path)

    if path.exists():
        return path

    project_root = Path(__file__).resolve().parent.parent
    candidates = [
        project_root / "benchmarks" / path,
        project_root / "benchmarks" / path.name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Benchmark file not found: {file_path}. "
        "Checked direct path and benchmarks/."
    )


def load_benchmark(file_path):
    file_path = resolve_benchmark_path(file_path)

    nodes = {}
    drone_eligible_customers = []

    n_customers = None
    drone_endurance = None
    truck_speed = None
    drone_speed = None
    launch_time = None
    retrieve_time = None
    time_unit = "hours"
    edge_weight_type = None

    reading_nodes = False
    reading_eligible = False
    has_drone_eligible_section = False
    eligible_from_node_column = set()

    with open(file_path, "r") as file:
        lines = [line.strip() for line in file if line.strip()]

    for line in lines:
        upper_line = line.upper()

        if upper_line.startswith("CUSTOMER_SIZE"):
            n_customers = int(line.split(":")[1].strip())

        elif upper_line.startswith("DRONE_ENDURANCE") or upper_line.startswith("ENDURANCE"):
            drone_endurance = float(line.split(":")[1].strip())

        elif upper_line.startswith("TRUCK_SPEED"):
            truck_speed = float(line.split(":")[1].strip())

        elif upper_line.startswith("DRONE_SPEED"):
            drone_speed = float(line.split(":")[1].strip())

        elif upper_line.startswith("LAUNCH_TIME"):
            launch_time = float(line.split(":")[1].strip())

        elif upper_line.startswith("RETRIEVE_TIME") or upper_line.startswith("RETRIEVAL_TIME"):
            retrieve_time = float(line.split(":")[1].strip())

        elif upper_line.startswith("TIME_UNIT"):
            time_unit = line.split(":")[1].strip().lower()

        elif upper_line.startswith("EDGE_WEIGHT_TYPE"):
            if ":" in line:
                edge_weight_type = line.split(":", 1)[1].strip()
            else:
                parts = line.split()
                edge_weight_type = parts[-1] if len(parts) > 1 else "EUC_2D"

        elif upper_line.startswith("NODE_COORD_SECTION"):
            reading_nodes = True
            reading_eligible = False
            continue

        elif upper_line.startswith("DRONE_ELIGIBLE_SECTION"):
            reading_nodes = False
            reading_eligible = True
            has_drone_eligible_section = True
            continue

        elif upper_line.startswith("EOF"):
            break

        elif reading_nodes:
            parts = line.split()

            if len(parts) >= 3:
                node_id = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])

                nodes[node_id] = (x, y)
                # Optional 4th column: drone eligibility flag (0/1).
                if len(parts) >= 4:
                    try:
                        eligibility_flag = int(parts[3])
                        if node_id != 0 and eligibility_flag == 1:
                            eligible_from_node_column.add(node_id)
                    except ValueError:
                        pass

        elif reading_eligible:
            parts = line.split()

            for part in parts:
                node_id = int(part)

                if node_id != 0:
                    drone_eligible_customers.append(node_id)

    customers = [node for node in nodes if node != 0]

    if n_customers is not None and len(customers) != n_customers:
        print(
            f"Warning: benchmark says {n_customers} customers, "
            f"but {len(customers)} customers were read."
        )

    if not drone_eligible_customers:
        if not has_drone_eligible_section and eligible_from_node_column:
            drone_eligible_customers = sorted(eligible_from_node_column)
        else:
            drone_eligible_customers = customers[:]
    else:
        drone_eligible_customers = sorted(set(drone_eligible_customers))

    if not drone_eligible_customers:
        drone_eligible_customers = customers[:]

    if drone_endurance is None:
        drone_endurance = 20

    if truck_speed is None:
        truck_speed = 40

    if drone_speed is None:
        drone_speed = 40

    if launch_time is None:
        launch_time = 1

    if retrieve_time is None:
        retrieve_time = 1

    return {
        "file_path": str(file_path),
        "nodes": nodes,
        "customers": customers,
        "drone_eligible_customers": drone_eligible_customers,
        "drone_endurance": drone_endurance,
        "truck_speed": truck_speed,
        "drone_speed": drone_speed,
        "launch_time": launch_time,
        "retrieve_time": retrieve_time,
        "time_unit": time_unit,
        "edge_weight_type": edge_weight_type,
    }