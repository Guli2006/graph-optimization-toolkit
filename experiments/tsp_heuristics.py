"""How far from optimal are TSP heuristics on random Euclidean instances?

For n ≤ 13 we know the exact optimum (Held–Karp), so we can measure the true
optimality gap  (heuristic − OPT) / OPT  of nearest neighbour, 2-opt and
iterated local search.
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graphopt as go  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
SIZES = [6, 8, 10, 12, 14, 16]
SEEDS = range(15)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    gaps = {"nearest neighbour": {}, "NN + 2-opt": {}, "iterated local search": {}}
    hk_time = {}
    for n in SIZES:
        for k in gaps:
            gaps[k][n] = []
        times = []
        for s in SEEDS:
            _, d = go.euclidean_instance(n, seed=1000 * n + s)
            t0 = time.perf_counter()
            opt, _ = go.held_karp(d)
            times.append(time.perf_counter() - t0)
            nn = go.nearest_neighbor(d)
            tours = {
                "nearest neighbour": nn,
                "NN + 2-opt": go.two_opt(d, nn),
                "iterated local search": go.double_bridge_ils(d, iterations=100, seed=s),
            }
            for k, t in tours.items():
                gaps[k][n].append(100 * (go.tour_length(d, t) - opt) / opt)
        hk_time[n] = statistics.median(times)

    print("Mean optimality gap (%) over", len(SEEDS), "instances per size")
    print("n    " + "  ".join(f"{k:>22}" for k in gaps) + "   Held-Karp time")
    for n in SIZES:
        row = "  ".join(f"{statistics.mean(gaps[k][n]):22.2f}" for k in gaps)
        print(f"{n:<4} {row}   {hk_time[n]*1000:9.1f} ms")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for k, marker in zip(gaps, "osD"):
        ax1.plot(SIZES, [statistics.mean(gaps[k][n]) for n in SIZES], marker=marker, label=k)
    ax1.set_xlabel("number of cities n")
    ax1.set_ylabel("mean gap to optimum (%)")
    ax1.set_title("Heuristic quality vs exact Held–Karp optimum")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.semilogy(SIZES, [hk_time[n] * 1000 for n in SIZES], marker="o", color="C3")
    ax2.set_xlabel("number of cities n")
    ax2.set_ylabel("Held–Karp time (ms, log)")
    ax2.set_title("Exact DP cost grows like n²·2ⁿ")
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG / "tsp_heuristics.png", dpi=130)


if __name__ == "__main__":
    main()
