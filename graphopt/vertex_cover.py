"""Minimum (weighted) vertex cover: exact ILP vs. approximation algorithms.

Integer program
    minimise    Σ c_v x_v
    subject to  x_u + x_v ≥ 1       for every edge (u, v)
                x_v ∈ {0, 1}

* ilp_vertex_cover          – exact, solved with SciPy's MILP solver (HiGHS)
* lp_rounding_vertex_cover  – solve the LP relaxation (0 ≤ x ≤ 1) and keep
                               every v with x_v ≥ 1/2  →  2-approximation
* matching_vertex_cover     – take both endpoints of a maximal matching
                               →  2-approximation (unweighted)

The LP relaxation also gives a LOWER bound, so we can measure the
integrality gap  OPT_ILP / OPT_LP  on random instances (see experiments/).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from .graph import Graph


def _constraints(g: Graph):
    edges = [(u, v) for u, v, _ in g.edges() if u != v]
    a = lil_matrix((len(edges), g.n))
    for r, (u, v) in enumerate(edges):
        a[r, u] = 1
        a[r, v] = 1
    return a.tocsr(), len(edges)


def ilp_vertex_cover(g: Graph, costs: Sequence[float] | None = None) -> Tuple[float, Set[int]]:
    c = np.ones(g.n) if costs is None else np.asarray(costs, dtype=float)
    a, m = _constraints(g)
    if m == 0:
        return 0.0, set()
    res = milp(c, constraints=LinearConstraint(a, lb=np.ones(m), ub=np.inf),
               integrality=np.ones(g.n), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(res.message)
    cover = {i for i in range(g.n) if res.x[i] > 0.5}
    return float(c[list(cover)].sum()) if cover else 0.0, cover


def lp_relaxation(g: Graph, costs: Sequence[float] | None = None) -> Tuple[float, np.ndarray]:
    c = np.ones(g.n) if costs is None else np.asarray(costs, dtype=float)
    a, m = _constraints(g)
    if m == 0:
        return 0.0, np.zeros(g.n)
    # linprog uses A_ub x <= b_ub, so negate x_u + x_v >= 1.
    res = linprog(c, A_ub=-a, b_ub=-np.ones(m), bounds=(0, 1), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun), res.x


def lp_rounding_vertex_cover(g: Graph, costs: Sequence[float] | None = None) -> Tuple[float, Set[int]]:
    c = np.ones(g.n) if costs is None else np.asarray(costs, dtype=float)
    _, x = lp_relaxation(g, c)
    cover = {i for i in range(g.n) if x[i] >= 0.5 - 1e-9}
    return float(sum(c[i] for i in cover)), cover


def matching_vertex_cover(g: Graph) -> Tuple[int, Set[int]]:
    cover: Set[int] = set()
    for u, v, _ in g.edges():
        if u != v and u not in cover and v not in cover:
            cover.update((u, v))
    return len(cover), cover


def is_vertex_cover(g: Graph, cover: Set[int]) -> bool:
    return all(u in cover or v in cover for u, v, _ in g.edges())


def summary(g: Graph) -> Dict[str, float]:
    lp, _ = lp_relaxation(g)
    opt, _ = ilp_vertex_cover(g)
    rnd, _ = lp_rounding_vertex_cover(g)
    mat, _ = matching_vertex_cover(g)
    return {"lp": lp, "opt": opt, "lp_rounding": rnd, "matching": mat}


__all__: List[str] = [
    "ilp_vertex_cover", "lp_relaxation", "lp_rounding_vertex_cover",
    "matching_vertex_cover", "is_vertex_cover", "summary",
]
