"""A small weighted graph type used by every algorithm in the package."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Tuple

Edge = Tuple[int, int, float]


@dataclass
class Graph:
    """Weighted graph on vertices 0..n-1 stored as adjacency lists.

    For undirected graphs every edge is stored in both directions in ``adj``
    but only once in ``edges()``.
    """

    n: int
    directed: bool = False
    adj: List[List[Tuple[int, float]]] = field(init=False)
    _edges: List[Edge] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.adj = [[] for _ in range(self.n)]

    def add_edge(self, u: int, v: int, w: float = 1.0) -> None:
        if not (0 <= u < self.n and 0 <= v < self.n):
            raise ValueError(f"edge ({u}, {v}) out of range for n={self.n}")
        self.adj[u].append((v, w))
        if not self.directed:
            self.adj[v].append((u, w))
        self._edges.append((u, v, w))

    def edges(self) -> List[Edge]:
        return list(self._edges)

    def neighbors(self, u: int) -> Iterator[Tuple[int, float]]:
        return iter(self.adj[u])

    @property
    def m(self) -> int:
        return len(self._edges)

    @classmethod
    def from_edges(cls, n: int, edges, directed: bool = False) -> "Graph":
        g = cls(n, directed)
        for e in edges:
            if len(e) == 2:
                g.add_edge(e[0], e[1])
            else:
                g.add_edge(e[0], e[1], e[2])
        return g

    @classmethod
    def random(cls, n: int, p: float, seed: int | None = None, directed: bool = False,
               weights: Tuple[float, float] = (1.0, 10.0)) -> "Graph":
        """Erdős–Rényi G(n, p) with uniform random edge weights."""
        rng = random.Random(seed)
        g = cls(n, directed)
        for u in range(n):
            for v in range(n) if directed else range(u + 1, n):
                if u != v and rng.random() < p:
                    g.add_edge(u, v, round(rng.uniform(*weights), 3))
        return g

    def to_matrix(self) -> List[List[float]]:
        inf = float("inf")
        d = [[inf] * self.n for _ in range(self.n)]
        for u in range(self.n):
            d[u][u] = 0.0
            for v, w in self.adj[u]:
                d[u][v] = min(d[u][v], w)
        return d

    def degree_sequence(self) -> Dict[int, int]:
        return {u: len(self.adj[u]) for u in range(self.n)}
