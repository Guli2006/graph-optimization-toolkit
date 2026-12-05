"""Minimum spanning trees / forests.

Kruskal: sort edges + union-find, O(E log E).
Prim:    binary heap, O(E log V).
Both return a minimum spanning FOREST if the graph is disconnected.
"""
from __future__ import annotations

import heapq
from typing import List, Tuple

from .graph import Edge, Graph


class DisjointSet:
    """Union-find with union by rank and path compression.

    Amortised cost per operation is O(α(n)), where α is the inverse
    Ackermann function (≤ 4 for any practical n).
    """

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.components -= 1
        return True


def kruskal(g: Graph) -> Tuple[float, List[Edge]]:
    if g.directed:
        raise ValueError("MST is defined for undirected graphs")
    ds = DisjointSet(g.n)
    tree: List[Edge] = []
    total = 0.0
    for u, v, w in sorted(g.edges(), key=lambda e: e[2]):
        if ds.union(u, v):
            tree.append((u, v, w))
            total += w
            if len(tree) == g.n - 1:
                break
    return total, tree


def prim(g: Graph) -> Tuple[float, List[Edge]]:
    if g.directed:
        raise ValueError("MST is defined for undirected graphs")
    in_tree = [False] * g.n
    tree: List[Edge] = []
    total = 0.0
    for start in range(g.n):  # loop handles disconnected graphs (forest)
        if in_tree[start]:
            continue
        in_tree[start] = True
        pq = [(w, start, v) for v, w in g.adj[start]]
        heapq.heapify(pq)
        while pq:
            w, u, v = heapq.heappop(pq)
            if in_tree[v]:
                continue
            in_tree[v] = True
            tree.append((u, v, w))
            total += w
            for x, wx in g.adj[v]:
                if not in_tree[x]:
                    heapq.heappush(pq, (wx, v, x))
    return total, tree
