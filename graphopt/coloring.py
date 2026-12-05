"""Graph colouring.

* greedy_coloring  – colour vertices in a given order with the smallest free
                      colour; uses at most Δ + 1 colours.
* welsh_powell     – greedy in non-increasing degree order.
* dsatur           – Brélaz's DSatur: always colour the vertex with the most
                      distinct colours among its neighbours (saturation).
                      Exact on bipartite graphs, cycles and wheels.
* chromatic_number – exact, by backtracking with DSatur ordering; for small
                      graphs only (the problem is NP-hard).
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Sequence

from .graph import Graph


def _neighbors(g: Graph) -> List[set]:
    return [{v for v, _ in g.adj[u] if v != u} for u in range(g.n)]


def greedy_coloring(g: Graph, order: Optional[Sequence[int]] = None) -> Dict[int, int]:
    nb = _neighbors(g)
    color: Dict[int, int] = {}
    for u in (order if order is not None else range(g.n)):
        used = {color[v] for v in nb[u] if v in color}
        c = 0
        while c in used:
            c += 1
        color[u] = c
    return color


def welsh_powell(g: Graph) -> Dict[int, int]:
    nb = _neighbors(g)
    return greedy_coloring(g, sorted(range(g.n), key=lambda u: -len(nb[u])))


def dsatur(g: Graph) -> Dict[int, int]:
    nb = _neighbors(g)
    color: Dict[int, int] = {}
    sat = [set() for _ in range(g.n)]
    # Max-heap on (saturation, degree); lazy updates.
    heap = [(0, -len(nb[u]), u) for u in range(g.n)]
    heapq.heapify(heap)
    while heap:
        neg_s, _, u = heapq.heappop(heap)
        if u in color or -neg_s != len(sat[u]):
            continue  # already coloured or stale entry
        c = 0
        while c in sat[u]:
            c += 1
        color[u] = c
        for v in nb[u]:
            if v not in color and c not in sat[v]:
                sat[v].add(c)
                heapq.heappush(heap, (-len(sat[v]), -len(nb[v]), v))
    return color


def is_proper(g: Graph, color: Dict[int, int]) -> bool:
    return all(color[u] != color[v] for u, v, _ in g.edges() if u != v)


def chromatic_number(g: Graph) -> int:
    if g.n == 0:
        return 0
    nb = _neighbors(g)
    upper = max(dsatur(g).values()) + 1
    order = sorted(range(g.n), key=lambda u: -len(nb[u]))
    color = [-1] * g.n

    def can_color(k: int, idx: int) -> bool:
        if idx == g.n:
            return True
        u = order[idx]
        used = {color[v] for v in nb[u]}
        max_used = max(color) if idx else -1
        # Symmetry breaking: never open more than one new colour at a time.
        for c in range(min(k, max_used + 2)):
            if c not in used:
                color[u] = c
                if can_color(k, idx + 1):
                    return True
                color[u] = -1
        return False

    for k in range(1, upper):
        color = [-1] * g.n
        if can_color(k, 0):
            return k
    return upper
