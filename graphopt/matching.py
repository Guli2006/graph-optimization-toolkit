"""Maximum bipartite matching (Hopcroft–Karp) and König's theorem.

Hopcroft–Karp finds a maximum matching in O(E √V) by augmenting along a
maximal set of vertex-disjoint shortest augmenting paths in each phase.

König's theorem: in a bipartite graph, |maximum matching| = |minimum vertex
cover|, and the cover can be constructed from the matching.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

INF = float("inf")


def hopcroft_karp(n_left: int, n_right: int, adj: List[List[int]]) -> Tuple[int, List[int], List[int]]:
    """``adj[u]`` lists right-vertices adjacent to left-vertex u.

    Returns (size, match_left, match_right) where match_left[u] is the right
    partner of u or -1.
    """
    match_l = [-1] * n_left
    match_r = [-1] * n_right
    dist = [0.0] * n_left

    def bfs() -> bool:
        q = deque()
        for u in range(n_left):
            if match_l[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = INF
        found = False
        while q:
            u = q.popleft()
            for v in adj[u]:
                w = match_r[v]
                if w == -1:
                    found = True
                elif dist[w] == INF:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return found

    def dfs(root: int) -> bool:
        # Iterative DFS along the layered graph.
        stack = [(root, iter(adj[root]))]
        path = []
        while stack:
            u, it = stack[-1]
            advanced = False
            for v in it:
                w = match_r[v]
                if w == -1:
                    # Augment along the stack.
                    path.append((u, v))
                    for a, b in path:
                        match_l[a] = b
                        match_r[b] = a
                    return True
                if dist[w] == dist[u] + 1:
                    path.append((u, v))
                    stack.append((w, iter(adj[w])))
                    advanced = True
                    break
            if not advanced:
                dist[u] = INF
                stack.pop()
                if path:
                    path.pop()
        return False

    size = 0
    while bfs():
        for u in range(n_left):
            if match_l[u] == -1 and dfs(u):
                size += 1
    return size, match_l, match_r


def konig_vertex_cover(n_left: int, n_right: int, adj: List[List[int]]) -> Dict[str, Set[int]]:
    """Minimum vertex cover of a bipartite graph via König's construction.

    Let Z be the vertices reachable from unmatched left vertices by
    alternating paths. Then (L \\ Z) ∪ (R ∩ Z) is a minimum vertex cover.
    """
    _, match_l, match_r = hopcroft_karp(n_left, n_right, adj)
    z_left: Set[int] = {u for u in range(n_left) if match_l[u] == -1}
    z_right: Set[int] = set()
    q = deque(z_left)
    while q:
        u = q.popleft()
        for v in adj[u]:  # non-matching edge L -> R
            if v not in z_right and match_l[u] != v:
                z_right.add(v)
                w = match_r[v]  # matching edge R -> L
                if w != -1 and w not in z_left:
                    z_left.add(w)
                    q.append(w)
    return {"left": set(range(n_left)) - z_left, "right": z_right}
