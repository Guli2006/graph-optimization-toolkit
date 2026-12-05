"""Maximum flow / minimum cut with Dinic's algorithm.

Dinic runs in O(V² E) in general and O(E √V) on unit-capacity bipartite
networks. By the max-flow min-cut theorem the value returned equals the
capacity of the minimum s-t cut, and the cut itself is recovered as the set
of vertices still reachable from s in the final residual graph.
"""
from __future__ import annotations

from collections import deque
from typing import List, Set, Tuple


class FlowNetwork:
    def __init__(self, n: int) -> None:
        self.n = n
        # Edge i and i ^ 1 are a forward/backward pair.
        self.to: List[int] = []
        self.cap: List[float] = []
        self.head: List[List[int]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, capacity: float) -> int:
        """Add arc u -> v. Returns the arc id (useful to read its flow later)."""
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.head[u].append(len(self.to))
        self.to.append(v)
        self.cap.append(capacity)
        self.head[v].append(len(self.to))
        self.to.append(u)
        self.cap.append(0.0)
        return len(self.to) - 2

    def flow_on(self, arc_id: int) -> float:
        return self.cap[arc_id ^ 1]  # residual of the reverse arc = flow sent

    # ------------------------------------------------------------- Dinic
    def _bfs_levels(self, s: int, t: int) -> bool:
        self.level = [-1] * self.n
        self.level[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for e in self.head[u]:
                v = self.to[e]
                if self.cap[e] > 1e-12 and self.level[v] < 0:
                    self.level[v] = self.level[u] + 1
                    q.append(v)
        return self.level[t] >= 0

    def _dfs_block(self, s: int, t: int) -> float:
        """Find a blocking flow with an iterative DFS (no recursion limit)."""
        total = 0.0
        while True:
            # Walk from s to t along level-increasing arcs.
            path: List[int] = []
            u = s
            while u != t:
                advanced = False
                while self.it[u] < len(self.head[u]):
                    e = self.head[u][self.it[u]]
                    v = self.to[e]
                    if self.cap[e] > 1e-12 and self.level[v] == self.level[u] + 1:
                        path.append(e)
                        u = v
                        advanced = True
                        break
                    self.it[u] += 1
                if not advanced:
                    if u == s:
                        return total
                    # Dead end: retreat and never try this vertex again.
                    self.level[u] = -1
                    e = path.pop()
                    u = self.to[e ^ 1]
                    self.it[u] += 1
            push = min(self.cap[e] for e in path)
            for e in path:
                self.cap[e] -= push
                self.cap[e ^ 1] += push
            total += push

    def max_flow(self, s: int, t: int) -> float:
        if s == t:
            raise ValueError("source and sink must differ")
        flow = 0.0
        while self._bfs_levels(s, t):
            self.it = [0] * self.n
            flow += self._dfs_block(s, t)
        return flow

    def min_cut(self, s: int) -> Tuple[Set[int], List[Tuple[int, int]]]:
        """Call after max_flow. Returns (S side of the cut, list of cut arcs)."""
        seen = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for e in self.head[u]:
                v = self.to[e]
                if self.cap[e] > 1e-12 and v not in seen:
                    seen.add(v)
                    q.append(v)
        cut = [(u, self.to[e]) for u in seen for e in self.head[u]
               if e % 2 == 0 and self.to[e] not in seen]
        return seen, cut
