"""
Reads experiments/results_tspd2.csv and prints a summary table
grouped by series, matching the format of Table 3 in Ha et al. (2018).

Usage:
    python3 -m experiments.summarize_tspd2
"""

import csv
import os
from collections import defaultdict

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "results_tspd2.csv")

PAPER_RESULTS = {
    "mbB101": {"grasp_best": 120.68, "hga_best": 115.65},
    "mbB102": {"grasp_best": 118.53, "hga_best": 118.39},
    "mbB103": {"grasp_best": 119.70, "hga_best": 116.21},
    "mbB104": {"grasp_best": 123.02, "hga_best": 118.71},
    "mbB105": {"grasp_best": 119.46, "hga_best": 115.78},
    "mbB106": {"grasp_best": 119.54, "hga_best": 114.31},
    "mbB107": {"grasp_best": 118.54, "hga_best": 115.52},
    "mbB108": {"grasp_best": 119.36, "hga_best": 117.90},
    "mbB109": {"grasp_best": 118.26, "hga_best": 117.64},
    "mbB110": {"grasp_best": 119.80, "hga_best": 117.38},
    "mbC101": {"grasp_best": 220.63, "hga_best": 215.07},
    "mbC102": {"grasp_best": 210.39, "hga_best": 209.23},
    "mbC103": {"grasp_best": 214.61, "hga_best": 212.02},
    "mbC104": {"grasp_best": 225.15, "hga_best": 212.08},
    "mbC105": {"grasp_best": 226.36, "hga_best": 223.06},
    "mbC106": {"grasp_best": 240.37, "hga_best": 234.01},
    "mbC107": {"grasp_best": 227.73, "hga_best": 222.27},
    "mbC108": {"grasp_best": 242.19, "hga_best": 234.26},
    "mbC109": {"grasp_best": 237.98, "hga_best": 226.01},
    "mbC110": {"grasp_best": 230.03, "hga_best": 226.17},
    "mbD101": {"grasp_best": 315.80, "hga_best": 306.39},
    "mbD102": {"grasp_best": 317.15, "hga_best": 313.93},
    "mbD103": {"grasp_best": 300.40, "hga_best": 295.86},
    "mbD104": {"grasp_best": 333.47, "hga_best": 323.72},
    "mbD105": {"grasp_best": 324.68, "hga_best": 321.46},
    "mbD106": {"grasp_best": 315.16, "hga_best": 313.21},
    "mbD107": {"grasp_best": 329.31, "hga_best": 316.65},
    "mbD108": {"grasp_best": 306.28, "hga_best": 293.76},
    "mbD109": {"grasp_best": 326.09, "hga_best": 317.85},
    "mbD110": {"grasp_best": 306.10, "hga_best": 305.51},
    "mbE101": {"grasp_best": 188.58, "hga_best": 187.67},
    "mbE102": {"grasp_best": 190.55, "hga_best": 187.21},
    "mbE103": {"grasp_best": 189.05, "hga_best": 188.09},
    "mbE104": {"grasp_best": 188.61, "hga_best": 186.23},
    "mbE105": {"grasp_best": 190.47, "hga_best": 187.71},
    "mbE106": {"grasp_best": 190.32, "hga_best": 189.16},
    "mbE107": {"grasp_best": 191.51, "hga_best": 190.39},
    "mbE108": {"grasp_best": 190.47, "hga_best": 189.02},
    "mbE109": {"grasp_best": 191.12, "hga_best": 189.76},
    "mbE110": {"grasp_best": 189.71, "hga_best": 189.45},
    "mbF101": {"grasp_best": 341.68, "hga_best": 322.94},
    "mbF102": {"grasp_best": 325.70, "hga_best": 308.74},
    "mbF103": {"grasp_best": 336.35, "hga_best": 309.67},
    "mbF104": {"grasp_best": 326.79, "hga_best": 311.37},
    "mbF105": {"grasp_best": 335.88, "hga_best": 314.82},
    "mbF106": {"grasp_best": 309.71, "hga_best": 294.38},
    "mbF107": {"grasp_best": 317.86, "hga_best": 311.41},
    "mbF108": {"grasp_best": 345.44, "hga_best": 323.74},
    "mbF109": {"grasp_best": 339.53, "hga_best": 315.56},
    "mbF110": {"grasp_best": 332.05, "hga_best": 312.70},
    "mbG101": {"grasp_best": 437.48, "hga_best": 417.92},
    "mbG102": {"grasp_best": 415.32, "hga_best": 389.64},
    "mbG103": {"grasp_best": 446.60, "hga_best": 411.47},
    "mbG104": {"grasp_best": 449.68, "hga_best": 433.09},
    "mbG105": {"grasp_best": 434.60, "hga_best": 421.05},
    "mbG106": {"grasp_best": 450.28, "hga_best": 415.46},
    "mbG107": {"grasp_best": 420.00, "hga_best": 409.31},
    "mbG108": {"grasp_best": 442.67, "hga_best": 406.51},
    "mbG109": {"grasp_best": 456.78, "hga_best": 428.16},
    "mbG110": {"grasp_best": 460.89, "hga_best": 426.82},
}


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
            row["feasible"] = row["feasible"] == "True"
            rows.append(row)
    return rows


def group_by_instance(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["instance"]].append(row)
    return grouped


def main():
    if not os.path.exists(RESULTS_CSV):
        print(f"Results file not found: {RESULTS_CSV}")
        print("Run experiments/run_experiments_tspd2.py first.")
        return

    rows = load_results()
    grouped = group_by_instance(rows)

    print()
    print("=" * 88)
    print("COMPUTATIONAL RESULTS vs Ha et al. (2018) - Min-Time Objective")
    print("=" * 88)
    print(
        f"{'Instance':<12} {'GRASP*':>10} {'HGA*':>10} {'Ours Best':>10} "
        f"{'Ours Avg':>10} {'vs HGA%':>8} {'Feasible':>9}"
    )
    print("-" * 88)

    series_gaps = defaultdict(list)

    for instance in sorted(grouped.keys()):
        seed_rows = grouped[instance]
        times = [r["best_min_time_minutes"] for r in seed_rows if r["best_min_time_minutes"]]
        n_feasible = sum(1 for r in seed_rows if r["feasible"])
        n_total = len(seed_rows)

        our_best = round(min(times), 4) if times else None
        our_avg = round(sum(times) / len(times), 4) if times else None

        paper = PAPER_RESULTS.get(instance, {})
        grasp_best = paper.get("grasp_best")
        hga_best = paper.get("hga_best")

        if our_best and hga_best:
            vs_hga = round((our_best - hga_best) / hga_best * 100, 2)
        else:
            vs_hga = None

        series = instance[2] if len(instance) > 2 else "?"
        if vs_hga is not None:
            series_gaps[series].append(vs_hga)

        grasp_str = f"{grasp_best:.2f}" if grasp_best else "n/a"
        hga_str = f"{hga_best:.2f}" if hga_best else "n/a"
        our_best_str = f"{our_best:.2f}" if our_best else "n/a"
        our_avg_str = f"{our_avg:.2f}" if our_avg else "n/a"
        vs_hga_str = f"{vs_hga:+.2f}%" if vs_hga is not None else "n/a"

        print(
            f"{instance:<12} {grasp_str:>10} {hga_str:>10} {our_best_str:>10} "
            f"{our_avg_str:>10} {vs_hga_str:>8} {n_feasible}/{n_total:>6}"
        )

    print()
    print("Series averages (vs HGA paper):")
    all_gaps = []
    for series in sorted(series_gaps.keys()):
        gaps = series_gaps[series]
        avg_gap = round(sum(gaps) / len(gaps), 2)
        all_gaps.extend(gaps)
        print(f"  Series {series}: {avg_gap:+.2f}%")

    if all_gaps:
        overall = round(sum(all_gaps) / len(all_gaps), 2)
        print(f"  Overall:  {overall:+.2f}%")

    print()
    print("* GRASP and HGA values from Ha et al. (2018), Table 3.")
    print("  Negative % = our result is better than paper's HGA.")


if __name__ == "__main__":
    main()
