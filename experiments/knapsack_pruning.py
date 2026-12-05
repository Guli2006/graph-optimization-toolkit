"""How much does the LP bound prune the 0/1-knapsack search tree?

Brute force explores 2^n subsets. Branch & bound with the fractional
(LP-relaxation) bound explores far fewer nodes. We compare "uncorrelated"
instances (value independent of weight) with "strongly correlated" ones
(value = weight + 10), which are known to be much harder for B&B.
"""
from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graphopt as go  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
SIZES = [10, 15, 20, 25, 30, 35, 40]


def instance(n: int, kind: str, seed: int):
    rng = random.Random(seed)
    w = [rng.randint(1, 100) for _ in range(n)]
    v = [rng.randint(1, 100) for _ in range(n)] if kind == "uncorrelated" else [x + 10 for x in w]
    return v, w, sum(w) // 2


def main() -> None:
    FIG.mkdir(exist_ok=True)
    res = {"uncorrelated": [], "strongly correlated": []}
    for n in SIZES:
        for kind in res:
            nodes = []
            for seed in range(10):
                v, w, cap = instance(n, kind, seed)
                val, _, explored = go.knapsack_branch_bound(v, w, cap)
                assert val == go.knapsack_dp(v, w, cap)[0]  # sanity check vs DP
                nodes.append(explored)
            res[kind].append(statistics.median(nodes))
        print(f"n={n:<3} uncorrelated={res['uncorrelated'][-1]:>9.0f}  "
              f"strongly correlated={res['strongly correlated'][-1]:>9.0f}  2^n={2**n:.2e}")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.semilogy(SIZES, [2**n for n in SIZES], "k--", label="brute force (2ⁿ)")
    for (k, v), m in zip(res.items(), "os"):
        ax.semilogy(SIZES, v, marker=m, label=f"branch & bound, {k}")
    ax.set_xlabel("number of items n")
    ax.set_ylabel("search-tree nodes explored (median of 10, log)")
    ax.set_title("LP-bound pruning in 0/1 knapsack branch & bound")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "knapsack_pruning.png", dpi=130)


if __name__ == "__main__":
    main()
