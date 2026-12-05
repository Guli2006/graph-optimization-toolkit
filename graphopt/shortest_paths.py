"""Single-source and all-pairs shortest paths.

| algorithm       | weights          | complexity           |
|-----------------|------------------|----------------------|
| dijkstra        | non-negative     | O((V + E) log V)     |
| bellman_ford    | any (detects neg. cycles) | O(V · E)    |
| floyd_warshall  | any, no neg. cycles | O(V³)             |
"""
from __future__ import annotations

import heapq
from typing import List, Optional, Tuple

from .graph import Graph

INF = float("inf")


class NegativeCycleError(ValueError):
    """Raised when a negative-weight cycle is reachable from the source."""


def dijkstra(g: Graph, src: int) -> Tuple[List[float], List[Optional[int]]]:
    """Return (dist, parent). Uses a binary heap with lazy deletion."""
    dist = [INF] * g.n
    parent: List[Optional[int]] = [None] * g.n
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue  # stale entry
        for v, w in g.adj[u]:
            if w < 0:
                raise ValueError("Dijkstra requires non-negative weights")
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent


def bellman_ford(g: Graph, src: int) -> Tuple[List[float], List[Optional[int]]]:
    """Return (dist, parent); raise NegativeCycleError if one is reachable."""
    dist = [INF] * g.n
    parent: List[Optional[int]] = [None] * g.n
    dist[src] = 0.0
    arcs = [(u, v, w) for u in range(g.n) for v, w in g.adj[u]]
    for _ in range(g.n - 1):
        changed = False
        for u, v, w in arcs:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                changed = True
        if not changed:  # early exit: already converged
            break
    for u, v, w in arcs:
        if dist[u] + w < dist[v]:
            raise NegativeCycleError(f"negative cycle reachable via edge ({u}, {v})")
    return dist, parent


def floyd_warshall(g: Graph) -> List[List[float]]:
    d = g.to_matrix()
    n = g.n
    for k in range(n):
        dk = d[k]
        for i in range(n):
            dik = d[i][k]
            if dik == INF:
                continue
            di = d[i]
            for j in range(n):
                nd = dik + dk[j]
                if nd < di[j]:
                    di[j] = nd
    for i in range(n):
        if d[i][i] < 0:
            raise NegativeCycleError(f"negative cycle through vertex {i}")
    return d


def reconstruct_path(parent: List[Optional[int]], target: int) -> List[int]:
    """Follow parent pointers back from target. Returns [] if unreachable."""
    path = []
    cur: Optional[int] = target
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path
