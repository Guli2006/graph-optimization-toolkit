"""Cross-validation against NetworkX and brute force on many random instances."""
import itertools
import math
import random

import networkx as nx
import pytest

import graphopt as go


def to_nx(g: go.Graph):
    h = nx.DiGraph() if g.directed else nx.Graph()
    h.add_nodes_from(range(g.n))
    for u, v, w in g.edges():
        if h.has_edge(u, v):
            w = min(w, h[u][v]["weight"])
        h.add_edge(u, v, weight=w)
    return h


SEEDS = range(25)


# ------------------------------------------------------------ shortest paths
@pytest.mark.parametrize("seed", SEEDS)
def test_dijkstra_and_bellman_ford_match_networkx(seed):
    g = go.Graph.random(30, 0.15, seed=seed, directed=seed % 2 == 0)
    ref = nx.single_source_dijkstra_path_length(to_nx(g), 0)
    for algo in (go.dijkstra, go.bellman_ford):
        dist, parent = algo(g, 0)
        for v in range(g.n):
            if v in ref:
                assert dist[v] == pytest.approx(ref[v])
                path = go.reconstruct_path(parent, v)
                assert path[0] == 0 and path[-1] == v
            else:
                assert dist[v] == math.inf


@pytest.mark.parametrize("seed", range(10))
def test_floyd_warshall_matches_dijkstra(seed):
    g = go.Graph.random(20, 0.2, seed=seed, directed=True)
    d = go.floyd_warshall(g)
    for s in range(g.n):
        dist, _ = go.dijkstra(g, s)
        assert d[s] == pytest.approx(dist)


def test_bellman_ford_negative_edges_and_cycle():
    g = go.Graph.from_edges(4, [(0, 1, 4), (0, 2, 5), (2, 1, -3), (1, 3, 2)], directed=True)
    dist, _ = go.bellman_ford(g, 0)
    assert dist == [0, 2, 5, 4]
    g.add_edge(3, 2, -10)  # creates cycle 2 -> 1 -> 3 -> 2 of weight -11
    with pytest.raises(go.NegativeCycleError):
        go.bellman_ford(g, 0)
    with pytest.raises(go.NegativeCycleError):
        go.floyd_warshall(g)


# ----------------------------------------------------------------------- MST
@pytest.mark.parametrize("seed", SEEDS)
def test_mst_weight_matches_networkx(seed):
    g = go.Graph.random(40, 0.1, seed=seed)
    ref = sum(d["weight"] for *_, d in nx.minimum_spanning_edges(to_nx(g), data=True))
    for algo in (go.kruskal, go.prim):
        total, tree = algo(g)
        assert total == pytest.approx(ref)
        ds = go.DisjointSet(g.n)
        assert all(ds.union(u, v) for u, v, _ in tree)  # acyclic


# ---------------------------------------------------------------------- flow
@pytest.mark.parametrize("seed", SEEDS)
def test_max_flow_matches_networkx_and_min_cut(seed):
    rng = random.Random(seed)
    n = 15
    net = go.FlowNetwork(n)
    h = nx.DiGraph()
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.25:
                c = rng.randint(1, 20)
                net.add_edge(u, v, c)
                if h.has_edge(u, v):
                    h[u][v]["capacity"] += c
                else:
                    h.add_edge(u, v, capacity=c)
    h.add_nodes_from(range(n))
    value = net.max_flow(0, n - 1)
    assert value == pytest.approx(nx.maximum_flow_value(h, 0, n - 1))
    side, cut = net.min_cut(0)
    assert 0 in side and n - 1 not in side
    cut_capacity = sum(h[u][v]["capacity"] for u, v in set(cut))
    assert cut_capacity == pytest.approx(value)  # max-flow = min-cut


# ------------------------------------------------------------------ matching
@pytest.mark.parametrize("seed", SEEDS)
def test_hopcroft_karp_and_konig(seed):
    rng = random.Random(seed)
    nl, nr = rng.randint(1, 20), rng.randint(1, 20)
    adj = [[v for v in range(nr) if rng.random() < 0.2] for _ in range(nl)]
    size, ml, mr = go.hopcroft_karp(nl, nr, adj)

    b = nx.Graph()
    b.add_nodes_from(range(nl))
    b.add_nodes_from(range(nl, nl + nr))
    b.add_edges_from((u, nl + v) for u in range(nl) for v in adj[u])
    ref = len(nx.bipartite.maximum_matching(b, top_nodes=range(nl))) // 2
    assert size == ref
    assert all(ml[u] == -1 or mr[ml[u]] == u for u in range(nl))

    cover = go.konig_vertex_cover(nl, nr, adj)
    assert len(cover["left"]) + len(cover["right"]) == size  # König's theorem
    for u in range(nl):
        for v in adj[u]:
            assert u in cover["left"] or v in cover["right"]


# ----------------------------------------------------------------------- TSP
@pytest.mark.parametrize("n", range(2, 9))
def test_held_karp_matches_brute_force(n):
    _, dist = go.euclidean_instance(n, seed=n)
    best = min(go.tour_length(dist, (0,) + p) for p in itertools.permutations(range(1, n)))
    length, tour = go.held_karp(dist)
    assert length == pytest.approx(best)
    assert sorted(tour) == list(range(n))
    assert go.tour_length(dist, tour) == pytest.approx(length)


@pytest.mark.parametrize("seed", range(5))
def test_heuristics_return_valid_tours_and_never_beat_optimum(seed):
    _, dist = go.euclidean_instance(11, seed=seed)
    opt, _ = go.held_karp(dist)
    nn = go.nearest_neighbor(dist)
    t2 = go.two_opt(dist, nn)
    ils = go.double_bridge_ils(dist, iterations=50, seed=seed)
    for t in (nn, t2, ils):
        assert sorted(t) == list(range(11))
        assert go.tour_length(dist, t) >= opt - 1e-9
    assert go.tour_length(dist, t2) <= go.tour_length(dist, nn) + 1e-9


# ------------------------------------------------------------------ knapsack
@pytest.mark.parametrize("seed", SEEDS)
def test_knapsack_methods_agree_with_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 12)
    values = [rng.randint(1, 50) for _ in range(n)]
    weights = [rng.randint(1, 30) for _ in range(n)]
    cap = rng.randint(1, 80)
    brute = max(
        sum(values[i] for i in s)
        for r in range(n + 1)
        for s in itertools.combinations(range(n), r)
        if sum(weights[i] for i in s) <= cap
    )
    dp_val, dp_items = go.knapsack_dp(values, weights, cap)
    bb_val, bb_items, _ = go.knapsack_branch_bound(values, weights, cap)
    assert dp_val == brute and bb_val == brute
    for items in (dp_items, bb_items):
        assert sum(weights[i] for i in items) <= cap
        assert sum(values[i] for i in items) == brute
    assert go.fractional_bound(values, weights, cap) >= brute - 1e-9


# -------------------------------------------------------------- vertex cover
@pytest.mark.parametrize("seed", range(15))
def test_vertex_cover_exact_and_approximations(seed):
    g = go.Graph.random(12, 0.3, seed=seed)
    brute = min(
        r for r in range(g.n + 1)
        for s in itertools.combinations(range(g.n), r)
        if go.is_vertex_cover(g, set(s))
    )
    opt, cover = go.ilp_vertex_cover(g)
    assert opt == brute and go.is_vertex_cover(g, cover)
    lp, _ = go.lp_relaxation(g)
    assert lp <= opt + 1e-9
    for approx in (go.lp_rounding_vertex_cover, go.matching_vertex_cover):
        val, c = approx(g)
        assert go.is_vertex_cover(g, c)
        assert val <= 2 * opt + 1e-9


# ------------------------------------------------------------------ colouring
@pytest.mark.parametrize("seed", range(15))
def test_colourings_are_proper_and_chromatic_number_correct(seed):
    g = go.Graph.random(10, 0.4, seed=seed)
    for algo in (go.greedy_coloring, go.welsh_powell, go.dsatur):
        assert go.is_proper(g, algo(g))
    k = go.chromatic_number(g)
    # brute force: smallest k with a proper k-colouring
    edges = [(u, v) for u, v, _ in g.edges()]
    brute = next(
        c for c in range(1, g.n + 1)
        if any(all(col[u] != col[v] for u, v in edges) for col in itertools.product(range(c), repeat=g.n))
    )
    assert k == brute


def test_dsatur_is_exact_on_bipartite_and_odd_cycle():
    even = go.Graph.from_edges(6, [(i, (i + 1) % 6) for i in range(6)])
    odd = go.Graph.from_edges(7, [(i, (i + 1) % 7) for i in range(7)])
    assert max(go.dsatur(even).values()) + 1 == 2
    assert max(go.dsatur(odd).values()) + 1 == 3
