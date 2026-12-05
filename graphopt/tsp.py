"""Travelling Salesman Problem: exact and heuristic methods.

* held_karp           – exact dynamic programming over subsets, O(n² 2ⁿ)
                         time and O(n 2ⁿ) memory; practical up to n ≈ 18.
* nearest_neighbor    – greedy construction, O(n²). No constant-factor
                         guarantee on general metric instances.
* two_opt             – local search: repeatedly reverse a segment while
                         that shortens the tour.
* double_bridge_ils   – iterated local search: 2-opt + random "double-bridge"
                         kicks to escape local optima.

Distances are given as a full n×n matrix (list of lists).
"""
from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

Matrix = Sequence[Sequence[float]]


def tour_length(dist: Matrix, tour: Sequence[int]) -> float:
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


def euclidean_instance(n: int, seed: int = 0) -> Tuple[List[Tuple[float, float]], List[List[float]]]:
    rng = random.Random(seed)
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    dist = [[math.dist(p, q) for q in pts] for p in pts]
    return pts, dist


def held_karp(dist: Matrix) -> Tuple[float, List[int]]:
    """Exact optimum. dp[mask][j] = shortest path that starts at 0, visits
    exactly the cities in ``mask`` (which always contains 0) and ends at j."""
    n = len(dist)
    if n <= 1:
        return 0.0, list(range(n))
    if n > 20:
        raise ValueError("Held–Karp needs O(n·2^n) memory; use a heuristic for n > 20")
    full = 1 << n
    INF = float("inf")
    dp = [[INF] * n for _ in range(full)]
    parent = [[-1] * n for _ in range(full)]
    dp[1][0] = 0.0
    for mask in range(1, full, 2):  # only masks containing city 0
        row = dp[mask]
        for j in range(n):
            cur = row[j]
            if cur == INF or not (mask >> j) & 1:
                continue
            dj = dist[j]
            for k in range(1, n):
                if (mask >> k) & 1:
                    continue
                nm = mask | (1 << k)
                cand = cur + dj[k]
                if cand < dp[nm][k]:
                    dp[nm][k] = cand
                    parent[nm][k] = j
    last_mask = full - 1
    best, last = min((dp[last_mask][j] + dist[j][0], j) for j in range(1, n))
    # Walk parents back to rebuild the tour.
    tour = []
    mask, j = last_mask, last
    while j != -1:
        tour.append(j)
        pj = parent[mask][j]
        mask ^= 1 << j
        j = pj
    tour.reverse()
    return best, tour


def nearest_neighbor(dist: Matrix, start: int = 0) -> List[int]:
    n = len(dist)
    unvisited = set(range(n)) - {start}
    tour = [start]
    while unvisited:
        last = tour[-1]
        nxt = min(unvisited, key=lambda c: dist[last][c])
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour


def two_opt(dist: Matrix, tour: Sequence[int]) -> List[int]:
    """First-improvement 2-opt. Assumes a symmetric distance matrix."""
    t = list(tour)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = t[i], t[i + 1]
            for j in range(i + 2, n if i > 0 else n - 1):
                c, d = t[j], t[(j + 1) % n]
                delta = dist[a][c] + dist[b][d] - dist[a][b] - dist[c][d]
                if delta < -1e-12:
                    t[i + 1:j + 1] = reversed(t[i + 1:j + 1])
                    improved = True
                    a, b = t[i], t[i + 1]
    return t


def double_bridge_ils(dist: Matrix, iterations: int = 200, seed: int = 0) -> List[int]:
    rng = random.Random(seed)
    best = two_opt(dist, nearest_neighbor(dist))
    best_len = tour_length(dist, best)
    n = len(best)
    if n < 8:
        return best
    cur, cur_len = best, best_len
    for _ in range(iterations):
        p1, p2, p3 = sorted(rng.sample(range(1, n), 3))
        kicked = cur[:p1] + cur[p3:] + cur[p2:p3] + cur[p1:p2]
        cand = two_opt(dist, kicked)
        cand_len = tour_length(dist, cand)
        if cand_len < cur_len:
            cur, cur_len = cand, cand_len
            if cur_len < best_len:
                best, best_len = cur, cur_len
    return best
