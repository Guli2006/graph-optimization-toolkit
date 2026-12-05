"""Exact ILP vs LP relaxation vs 2-approximations for minimum vertex cover.

For each edge density p we generate random graphs G(40, p) and report:
  * integrality gap   OPT / LP          (how loose the LP bound is)
  * LP-rounding ratio ALG / OPT         (guaranteed ≤ 2)
  * matching ratio    ALG / OPT         (guaranteed ≤ 2)
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graphopt as go  # noqa: E402
from graphopt.vertex_cover import summary  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
DENSITIES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


def main() -> None:
    FIG.mkdir(exist_ok=True)
    series = {"integrality gap (OPT / LP)": [], "LP rounding / OPT": [], "maximal matching / OPT": []}
    for p in DENSITIES:
        gap, rnd, mat = [], [], []
        for seed in range(20):
            s = summary(go.Graph.random(40, p, seed=seed))
            if s["opt"] == 0:
                continue
            gap.append(s["opt"] / s["lp"])
            rnd.append(s["lp_rounding"] / s["opt"])
            mat.append(s["matching"] / s["opt"])
        for key, vals in zip(series, (gap, rnd, mat)):
            series[key].append(statistics.mean(vals))
        print(f"p={p:<4}  OPT/LP={series['integrality gap (OPT / LP)'][-1]:.3f}  "
              f"round/OPT={series['LP rounding / OPT'][-1]:.3f}  "
              f"match/OPT={series['maximal matching / OPT'][-1]:.3f}")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (k, v), marker in zip(series.items(), "osD"):
        ax.plot(DENSITIES, v, marker=marker, label=k)
    ax.axhline(2, ls="--", color="grey", lw=1)
    ax.text(DENSITIES[0], 2.02, "worst-case guarantee = 2", color="grey", fontsize=9)
    ax.set_xlabel("edge probability p   (n = 40, 20 graphs per point)")
    ax.set_ylabel("ratio")
    ax.set_title("Minimum vertex cover: ILP vs LP relaxation vs approximations")
    ax.set_ylim(0.95, 2.15)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "vertex_cover_gap.png", dpi=130)


if __name__ == "__main__":
    main()
