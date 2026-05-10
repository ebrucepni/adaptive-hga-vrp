"""
Reads experiments/results.csv and prints a summary table grouped by dataset.

Usage:
    python3 -m experiments.summarize_results
"""

import csv
import os
from collections import defaultdict

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "results.csv")


def load_results():
    rows = []
    with open(RESULTS_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["best_min_time_minutes"] = (
                float(row["best_min_time_minutes"])
                if row["best_min_time_minutes"]
                else None
            )
            row["runtime_seconds"] = float(row["runtime_seconds"])
            row["feasible"] = row["feasible"] == "True"
            rows.append(row)
    return rows


def group_by_instance(rows):
    grouped = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["instance_index"])
        grouped[key].append(row)
    return grouped


def instance_stats(seed_rows):
    times = [r["best_min_time_minutes"] for r in seed_rows if r["best_min_time_minutes"] is not None]
    n_feasible = sum(1 for r in seed_rows if r["feasible"])
    n_total = len(seed_rows)
    avg_runtime = sum(r["runtime_seconds"] for r in seed_rows) / n_total

    return {
        "n_runs": n_total,
        "n_feasible": n_feasible,
        "best": min(times) if times else None,
        "avg": sum(times) / len(times) if times else None,
        "worst": max(times) if times else None,
        "avg_runtime": avg_runtime,
    }


def dataset_stats(instance_stats_list):
    bests = [s["best"] for s in instance_stats_list if s["best"] is not None]
    avgs = [s["avg"] for s in instance_stats_list if s["avg"] is not None]
    runtimes = [s["avg_runtime"] for s in instance_stats_list]

    return {
        "n_instances": len(instance_stats_list),
        "avg_best": sum(bests) / len(bests) if bests else None,
        "avg_avg": sum(avgs) / len(avgs) if avgs else None,
        "avg_runtime": sum(runtimes) / len(runtimes) if runtimes else None,
    }


def print_table(rows):
    grouped = group_by_instance(rows)

    datasets = {}
    for (dataset, instance_index), seed_rows in sorted(grouped.items()):
        stats = instance_stats(seed_rows)
        if dataset not in datasets:
            datasets[dataset] = []
        datasets[dataset].append(stats)

    print()
    print("=" * 72)
    print("COMPUTATIONAL RESULTS SUMMARY")
    print("=" * 72)
    print(f"{'Dataset':<20} {'Instances':>9} {'Avg Best':>12} {'Avg Avg':>12} {'Avg RT(s)':>10}")
    print("-" * 72)

    for dataset_name, stats_list in datasets.items():
        ds = dataset_stats(stats_list)
        avg_best = f"{ds['avg_best']:.4f}" if ds["avg_best"] is not None else "n/a"
        avg_avg = f"{ds['avg_avg']:.4f}" if ds["avg_avg"] is not None else "n/a"
        avg_rt = f"{ds['avg_runtime']:.1f}" if ds["avg_runtime"] is not None else "n/a"
        print(f"{dataset_name:<20} {ds['n_instances']:>9} {avg_best:>12} {avg_avg:>12} {avg_rt:>10}")

    print()
    print("Per-instance detail:")
    print()

    for dataset_name, stats_list in datasets.items():
        print(f"  {dataset_name}")
        print(f"  {'Instance':>8} {'Best':>12} {'Avg':>12} {'Worst':>12} {'Feasible':>10} {'RT(s)':>8}")
        print(f"  {'-'*64}")
        for i, s in enumerate(stats_list):
            best = f"{s['best']:.4f}" if s["best"] is not None else "n/a"
            avg = f"{s['avg']:.4f}" if s["avg"] is not None else "n/a"
            worst = f"{s['worst']:.4f}" if s["worst"] is not None else "n/a"
            feasible = f"{s['n_feasible']}/{s['n_runs']}"
            rt = f"{s['avg_runtime']:.1f}"
            print(f"  {i:>8} {best:>12} {avg:>12} {worst:>12} {feasible:>10} {rt:>8}")
        print()


def main():
    if not os.path.exists(RESULTS_CSV):
        print(f"Results file not found: {RESULTS_CSV}")
        print("Run experiments/run_experiments.py first.")
        return
    rows = load_results()
    print_table(rows)


if __name__ == "__main__":
    main()
