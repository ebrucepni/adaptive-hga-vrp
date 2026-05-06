# TSP-D Adaptive Hybrid Genetic Algorithm

This repository contains the core implementation of an Adaptive Hybrid Genetic Algorithm (AHGA) for the Traveling Salesman Problem with Drone (TSP-D). The implementation keeps the benchmark loader, split/restore flow, adaptive local-search operator selection, feasibility/repair handling, and fixed paper-aligned parameters.

## Reference Paper

This implementation is inspired by the following Adaptive Hybrid Genetic Algorithm (AHGA) framework for the Traveling Salesman Problem with Drone (TSP-D):

> [A Hybrid Genetic Algorithm for the Traveling Salesman Problem with Drone]
> Authors: [Q. M. Ha, Y. Deville, Q. D. Pham, M. H. H`a]
> Year: [2018]

The repository implements the main AHGA workflow, including:
- adaptive local-search operator selection,
- split and restore procedures,
- feasible/infeasible population management,
- repair and penalty mechanisms,
- diversification strategies,
- and benchmark-based evaluation.

Some implementation details are simplified for project scope and computational practicality.

## Benchmark Instances

Benchmark instance files are NOT included in this repository.nThe benchmark dataset used in this project is the Ha et al. (2018) TSP-D dataset referenced in the repository linked below.

Repo link: https://github.com/kaist-comet/TSPDroneLIB/tree/main

To reproduce experiments, download the benchmark `.txt` files and place them inside:

```text
benchmarks/
```

## Adaptive Local Search

Each local-search operator has a score. If an operator improves the solution, its score is increased. Otherwise, its score is decreased down to a minimum score. Selection probabilities are recalculated from current scores:

```text
P_i = S_i / sum(S_j)
```

The reward/penalty mechanism and probabilistic selection are kept unchanged.

## Project Structure

```text
tspd_project/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── runner.py
│   ├── benchmark_loader.py
│   ├── distance.py
│   ├── fitness.py
│   ├── drone.py
│   ├── population.py
│   ├── genetic_algorithm.py
│   ├── adaptive_operator.py
│   └── local_search.py
├── benchmarks    
└── experiments
```

## Fixed Parameters

Algorithm parameters are fixed in `src/config.py`:

```python
MU = 15
LAMBDA = 25
NB_ELITE = 6
EREF = 0.3
NCLOSE = 0.2
OMEGA = 1.0
ITER_NI = 2500
ITER_DIV = int(0.3 * ITER_NI)
```

The benchmark file name appears only in `src/main.py`:

`BENCHMARK_FILE`

Change that value to run an instance from `benchmarks/`.

## Run

From the project root:

```bash
python3 -m src.main
```

## Programmatic API

Test scripts can call the algorithm directly without running `src/main.py`:

```python
from src.runner import run_ahga

result = run_ahga("<benchmark-file>.txt", seed=1)
print(result["best_min_time_minutes"])
```

`run_ahga()` receives the benchmark file as an argument and reads all algorithm parameters from `src/config.py`.

Function signature:

```python
run_ahga(
    benchmark_file,
    seed=None,
    collect_history=False,
    verbose=False,
)
```

Arguments:

- `benchmark_file`: benchmark file name from `benchmarks/instances/` or a direct file path
- `seed`: optional random seed for reproducible runs
- `collect_history`: if `True`, stores iteration-level progress in `result["history"]`
- `verbose`: if `True`, prints iteration progress to the console

Return dictionary:

| Key | Meaning |
| --- | --- |
| `benchmark` | Parsed benchmark data returned by the loader |
| `best_individual` | Best feasible solution found; this is the final reportable solution |
| `best_min_time_minutes` | Best feasible min time in minutes |
| `best_penalized_individual` | Best solution by penalized cost during search; may be infeasible |
| `best_penalized_cost_minutes` | Penalized search score converted to minutes |
| `runtime_seconds` | Total runtime of the algorithm call |
| `iterations` | Number of completed iterations |
| `final_penalty` | Final penalty coefficient value |
| `operator_scores` | Final adaptive local-search operator scores |
| `history` | Iteration history; empty unless `collect_history=True` |
| `params` | Fixed algorithm parameters used in the run |

The final solution should be read from `best_individual` and `best_min_time_minutes`. `best_penalized_individual` is kept only for debugging/search analysis.

Example test usage:

```python
from src.runner import run_ahga

result = run_ahga("mbB101.txt", seed=1, collect_history=True)

assert result["best_individual"] is not None
assert result["best_individual"]["solution"]["is_feasible"] is True
assert result["best_min_time_minutes"] > 0
assert result["iterations"] > 0
```

## Final Reported Solution

Infeasible solutions may remain in the population with a penalty during the search. The final reported result is the best feasible solution, and its objective value is reported as `best min time`.


## Dependencies

The core algorithm uses only the Python standard library. Python 3.10+ is recommended.
