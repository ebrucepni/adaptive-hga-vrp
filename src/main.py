from src.config import BENCHMARK_FILE, ITER_DIV, ITER_NI, LAMBDA, MU, RANDOM_SEED
from src.runner import run_ahga



def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_best_solution(best_individual, best_min_time_minutes):
    print_section("FINAL BEST FEASIBLE SOLUTION")
    if best_individual is None:
        print("No feasible solution was found.")
        return

    print("Giant route:")
    print(best_individual["route"])
    print("\nTruck route:")
    print(best_individual["solution"]["truck_route"])
    print("\nDrone deliveries:")
    print(best_individual["solution"]["drone_deliveries"])
    print("\nFeasible:")
    print(best_individual["solution"].get("is_feasible", False))
    print("\nBest min time (minutes):")
    print(round(best_min_time_minutes, 4))


def main():
    print_section("AHGA for TSP-D")
    result = run_ahga(
        benchmark_file=BENCHMARK_FILE,
        seed=RANDOM_SEED,
        verbose=True,
    )
    benchmark = result["benchmark"]

    print_section("Run Summary")
    print("Benchmark file:", benchmark["file_path"])
    print("Edge weight type:", benchmark.get("edge_weight_type") or "EUC_2D")
    print("Number of customers:", len(benchmark["customers"]))
    print("Drone eligible customers:", len(benchmark["drone_eligible_customers"]))
    print("mu:", MU)
    print("lambda:", LAMBDA)
    print("IterNI:", ITER_NI)
    print("IterDIV:", ITER_DIV)
    print("Final penalty coefficient:", round(result["final_penalty"], 4))
    print("Best penalized cost (minutes):", round(result["best_penalized_cost_minutes"], 4))
    print("Runtime seconds:", round(result["runtime_seconds"], 4))

    print_best_solution(
        result["best_individual"],
        result["best_min_time_minutes"],
    )


if __name__ == "__main__":
    main()
