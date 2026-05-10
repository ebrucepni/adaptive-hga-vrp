"""
Computational experiments for the AHGA on Bogyrbayeva TSP-D benchmark instances.

Usage:
    python3 -m experiments.run_experiments

Results are saved to experiments/results.csv.
"""

import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.runner import run_ahga

BENCHMARK_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "benchmarks", "Bogyrbayeva"
)

DATASETS = [
    {
        "name": "Amsterdam-n10",
        "file": "Amsterdam/AmsterdamScaled-n10.txt",
        "n_customers": 9,
        "n_instances": 10,
    },
    {
        "name": "Amsterdam-n20",
        "file": "Amsterdam/AmsterdamScaled-n20.txt",
        "n_customers": 19,
        "n_instances": 10,
    },
    {
        "name": "Random-n20",
        "file": "Random/Random-n20.txt",
        "n_customers": 19,
        "n_instances": 10,
    },
    {
        "name": "Random-n50",
        "file": "Random/Random-n50.txt",
        "n_customers": 49,
        "n_instances": 10,
    },
]

SEEDS = [1, 2, 3, 4, 5]

DRONE_ENDURANCE = 0.5
TRUCK_SPEED = 40.0
DRONE_SPEED = 60.0
LAUNCH_TIME = 0.01
RETRIEVE_TIME = 0.01

OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "results.csv")
TEMP_BENCHMARK = os.path.join(
    os.path.dirname(__file__), "..", "benchmarks", "_temp_instance.txt"
)

CSV_FIELDS = [
    "dataset",
    "instance_index",
    "n_customers",
    "seed",
    "best_min_time_minutes",
    "runtime_seconds",
    "iterations",
    "feasible",
]


def parse_bogyrbayeva_line(line):
    vals = list(map(float, line.split()))
    return {i: (vals[2 * i], vals[2 * i + 1]) for i in range(len(vals) // 2)}


def write_temp_benchmark(nodes):
    customers = list(range(1, len(nodes)))
    with open(TEMP_BENCHMARK, "w") as f:
        f.write(f"CUSTOMER_SIZE: {len(customers)}\n")
        f.write(f"DRONE_ENDURANCE: {DRONE_ENDURANCE}\n")
        f.write(f"TRUCK_SPEED: {TRUCK_SPEED}\n")
        f.write(f"DRONE_SPEED: {DRONE_SPEED}\n")
        f.write(f"LAUNCH_TIME: {LAUNCH_TIME}\n")
        f.write(f"RETRIEVE_TIME: {RETRIEVE_TIME}\n")
        f.write("TIME_UNIT: hours\n")
        f.write("EDGE_WEIGHT_TYPE: EUC_2D\n")
        f.write("NODE_COORD_SECTION\n")
        for node_id, (x, y) in nodes.items():
            f.write(f"{node_id} {x} {y}\n")


def run_dataset(dataset, writer):
    filepath = os.path.join(BENCHMARK_ROOT, dataset["file"])
    if not os.path.exists(filepath):
        print(f"  File not found, skipping: {filepath}")
        return

    with open(filepath) as f:
        lines = [line.strip() for line in f if line.strip()]

    n_instances = min(dataset["n_instances"], len(lines))

    for instance_index in range(n_instances):
        nodes = parse_bogyrbayeva_line(lines[instance_index])
        write_temp_benchmark(nodes)

        seed_results = []

        for seed in SEEDS:
            result = run_ahga(TEMP_BENCHMARK, seed=seed)
            best_time = result["best_min_time_minutes"]
            feasible = result["best_individual"] is not None

            row = {
                "dataset": dataset["name"],
                "instance_index": instance_index,
                "n_customers": dataset["n_customers"],
                "seed": seed,
                "best_min_time_minutes": round(best_time, 4) if best_time else None,
                "runtime_seconds": round(result["runtime_seconds"], 2),
                "iterations": result["iterations"],
                "feasible": feasible,
            }
            writer.writerow(row)
            seed_results.append(best_time)

        valid = [x for x in seed_results if x is not None]
        avg = round(sum(valid) / len(valid), 4) if valid else None
        best = round(min(valid), 4) if valid else None
        print(
            f"  instance {instance_index:3d} | avg={avg} | best={best} | "
            f"feasible={sum(1 for x in seed_results if x is not None)}/{len(SEEDS)}"
        )


def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for dataset in DATASETS:
            print(
                f"\nDataset: {dataset['name']} "
                f"({dataset['n_instances']} instances x {len(SEEDS)} seeds)"
            )
            t0 = time.time()
            run_dataset(dataset, writer)
            csvfile.flush()
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s")

    print(f"\nResults saved to {OUTPUT_CSV}")

    if os.path.exists(TEMP_BENCHMARK):
        os.remove(TEMP_BENCHMARK)


if __name__ == "__main__":
    main()
