"""
Computational experiments for the AHGA on Ha et al. (2018) TSP-D benchmark instances.
Instance sets B through G from benchmarks/tspd2/.

Usage:
    python3 -m experiments.run_experiments_tspd2

Results are saved to experiments/results_tspd2.csv.
"""

import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.runner import run_ahga

BENCHMARK_DIR = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "tspd2")

SERIES = ["B", "C", "D", "E", "F", "G"]
INSTANCES_PER_SERIES = 10
SEEDS = [1, 2, 3, 4, 5]

OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "results_tspd2.csv")

CSV_FIELDS = [
    "instance",
    "series",
    "seed",
    "best_min_time_minutes",
    "runtime_seconds",
    "iterations",
    "feasible",
]


def instance_filename(series, number):
    return f"mb{series}1{number:02d}.txt"


def run_instance(filepath, seed):
    result = run_ahga(filepath, seed=seed)
    best_time = result["best_min_time_minutes"]
    return {
        "best_min_time_minutes": round(best_time, 4) if best_time else None,
        "runtime_seconds": round(result["runtime_seconds"], 2),
        "iterations": result["iterations"],
        "feasible": result["best_individual"] is not None,
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for series in SERIES:
            print(f"\nSeries {series} ({INSTANCES_PER_SERIES} instances x {len(SEEDS)} seeds)")
            t_series = time.time()

            for number in range(1, INSTANCES_PER_SERIES + 1):
                filename = instance_filename(series, number)
                filepath = os.path.join(BENCHMARK_DIR, filename)

                if not os.path.exists(filepath):
                    print(f"  {filename}: not found, skipping")
                    continue

                seed_times = []

                for seed in SEEDS:
                    run = run_instance(filepath, seed)
                    row = {
                        "instance": filename.replace(".txt", ""),
                        "series": series,
                        "seed": seed,
                        **run,
                    }
                    writer.writerow(row)
                    seed_times.append(run["best_min_time_minutes"])

                valid = [x for x in seed_times if x is not None]
                avg = round(sum(valid) / len(valid), 4) if valid else None
                best = round(min(valid), 4) if valid else None
                n_feasible = sum(1 for x in seed_times if x is not None)
                print(
                    f"  {filename.replace('.txt', '')}: avg={avg} | best={best} | "
                    f"feasible={n_feasible}/{len(SEEDS)}"
                )

            csvfile.flush()
            print(f"  Series {series} done in {time.time() - t_series:.1f}s")

    print(f"\nResults saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
