# graphopt — Graph Algorithms & Combinatorial Optimization

![CI](https://github.com/Guli2006/graph-optimization-toolkit/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Tests](https://img.shields.io/badge/tests-179%20passing-brightgreen) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A compact, readable Python library of classical graph algorithms and
combinatorial-optimization methods (exact and approximate), with **experiments
comparing them**: exact optimum vs. heuristic, ILP vs. LP relaxation, and
pruned vs. exhaustive search.

I built it to study the topics I want to do research in: **graph theory,
combinatorial optimization and mathematical programming**. Every algorithm is
**cross-validated against NetworkX and brute force** on hundreds of random instances.

## Contents

| Module | Algorithms | Complexity |
|---|---|---|
| `shortest_paths` | Dijkstra (binary heap), Bellman–Ford (negative-cycle detection), Floyd–Warshall | O((V+E) log V), O(VE), O(V³) |
| `mst` | Kruskal with union-find (rank + path compression), Prim | O(E log E), O(E log V) |
| `flow` | Dinic's max-flow, min s-t cut extraction | O(V²E) |
| `matching` | Hopcroft–Karp bipartite matching, **König** minimum vertex cover | O(E√V) |
| `tsp` | Held–Karp exact DP, nearest neighbour, 2-opt, iterated local search (double-bridge kicks) | O(n²2ⁿ) exact |
| `knapsack` | 0/1 DP, LP (fractional) bound, branch & bound | O(nW) / exponential worst case |
| `vertex_cover` | Exact **ILP** (SciPy/HiGHS), **LP relaxation**, LP-rounding 2-approx, matching 2-approx | NP-hard; 2-approximations |
| `coloring` | Greedy, Welsh–Powell, DSatur, exact chromatic number (backtracking) | NP-hard |

All implementations are iterative where recursion could hit Python's depth limit
(Dinic's blocking flow, Hopcroft–Karp's DFS, quicksort-style loops).

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                      # 179 tests
python examples/quickstart.py
```

```python
import graphopt as go

g = go.Graph.from_edges(5, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (3, 4, 3)])
dist, parent = go.dijkstra(g, 0)
go.reconstruct_path(parent, 4)          # [0, 2, 1, 3, 4]

_, d = go.euclidean_instance(12, seed=1)
opt, tour = go.held_karp(d)             # exact TSP optimum

pet = go.Graph.from_edges(10, [...])    # Petersen graph
go.ilp_vertex_cover(pet)[0]             # 6.0  (LP bound gives only 5.0)
go.chromatic_number(pet)                # 3
```

## Experiments

### 1. Vertex cover: ILP, LP relaxation and 2-approximations

`experiments/vertex_cover_gap.py`. 20 random graphs G(40, p) per density.

![Vertex cover](figures/vertex_cover_gap.png)

| p | OPT / LP (integrality gap) | LP rounding / OPT | matching / OPT |
|---|---|---|---|
| 0.05 | 1.003 | 1.013 | 1.753 |
| 0.10 | 1.090 | 1.687 | 1.554 |
| 0.30 | 1.480 | 1.352 | 1.281 |
| 0.70 | 1.752 | 1.141 | 1.130 |

Observations:
* On very sparse graphs (mostly forests) the LP relaxation is almost exact.
  Forests are bipartite, and the vertex-cover LP of a bipartite graph has an
  integral optimum (its constraint matrix is totally unimodular).
* As graphs get denser, odd cycles appear and the LP optimum moves towards
  the **all-½ solution** (value n/2). The LP bound becomes weak (gap → 2), and
  LP-rounding then selects nearly every vertex. Its ratio peaks around p = 0.1
  and falls again as OPT itself approaches n.
* Both approximations stay well within their worst-case guarantee of 2.

### 2. TSP: how good are heuristics?

`experiments/tsp_heuristics.py`. 15 random Euclidean instances per size, with exact optima from Held–Karp.

![TSP](figures/tsp_heuristics.png)

Nearest neighbour is typically **7–16 % above optimal**. Adding 2-opt brings
this down to **0–2.5 %**. Iterated local search found the exact optimum on
almost every instance up to n = 16, while Held–Karp's running time grows by about 6× for every two added cities.

### 3. Knapsack: how much does the LP bound prune?

`experiments/knapsack_pruning.py`. Median of 10 instances, verified against the DP optimum.

![Knapsack](figures/knapsack_pruning.png)

With n = 40 items, brute force would examine 2⁴⁰ ≈ 10¹² subsets. Branch & bound
with the fractional bound explores **~100 nodes** on uncorrelated instances, and
**~8 400** on strongly correlated ones (value = weight + 10), where all items
have similar value/weight ratios and the bound prunes far less. This matches the
known difficulty ranking of knapsack instance classes.

## Testing

`tests/test_graphopt.py` (179 tests) checks:

* shortest paths, MST weight, max-flow value and bipartite matching size against **NetworkX**;
* **max-flow = min-cut** and **König's theorem** (|matching| = |cover|) on every instance;
* Held–Karp, knapsack, vertex-cover ILP and chromatic number against **brute-force enumeration**;
* that heuristics never "beat" the optimum and approximations stay within their guarantee.

## Project layout

```
graphopt/        library (pure Python + NumPy/SciPy for the LP/ILP)
tests/           pytest suite
experiments/     reproducible experiments; output/ holds their printed results
figures/         plots generated by the experiments
examples/        quickstart script
```

## Ideas for future work

* Christofides' 1.5-approximation for metric TSP (needs minimum-weight perfect matching).
* Cutting planes (odd-cycle inequalities) to tighten the vertex-cover LP.
* Min-cost flow and its application to assignment problems.

## License

MIT © 2026 Guli Jumaniyazova
