"""A five-minute tour of graphopt. Run:  python examples/quickstart.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graphopt as go  # noqa: E402

# --- Shortest paths --------------------------------------------------------
g = go.Graph.from_edges(5, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 5), (3, 4, 3)])
dist, parent = go.dijkstra(g, 0)
print("Dijkstra distances from 0:", dist)
print("Shortest path 0 -> 4:     ", go.reconstruct_path(parent, 4))

# --- Minimum spanning tree -------------------------------------------------
weight, tree = go.kruskal(g)
print(f"MST weight {weight}: {tree}")

# --- Max flow / min cut ----------------------------------------------------
net = go.FlowNetwork(4)
for u, v, c in [(0, 1, 3), (0, 2, 2), (1, 2, 1), (1, 3, 2), (2, 3, 3)]:
    net.add_edge(u, v, c)
print("Max flow 0 -> 3:", net.max_flow(0, 3), "| min cut arcs:", net.min_cut(0)[1])

# --- Bipartite matching (e.g. students -> projects) ------------------------
likes = [[0, 1], [0], [1, 2]]  # student i can take these projects
size, match, _ = go.hopcroft_karp(3, 3, likes)
print("Assigned", size, "students:", {s: p for s, p in enumerate(match) if p != -1})

# --- TSP ------------------------------------------------------------------
_, d = go.euclidean_instance(12, seed=1)
opt, tour = go.held_karp(d)
heur = go.two_opt(d, go.nearest_neighbor(d))
print(f"TSP optimum {opt:.3f}; NN+2-opt {go.tour_length(d, heur):.3f}")

# --- 0/1 knapsack ---------------------------------------------------------
value, items = go.knapsack_dp([60, 100, 120], [10, 20, 30], 50)
print("Knapsack best value", value, "using items", items)

# --- Vertex cover: exact ILP vs LP bound ----------------------------------
pet = go.Graph.from_edges(10, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0),       # Petersen graph
                               (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
                               (5, 7), (7, 9), (9, 6), (6, 8), (8, 5)])
print("Petersen graph: min vertex cover =", go.ilp_vertex_cover(pet)[0],
      "| LP bound =", go.lp_relaxation(pet)[0],
      "| chromatic number =", go.chromatic_number(pet))
