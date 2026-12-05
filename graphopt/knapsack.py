"""0/1 knapsack: dynamic programming, branch & bound, and the LP bound.

* knapsack_dp            – O(n·W) pseudo-polynomial DP (integer weights)
* fractional_bound       – the LP relaxation optimum (greedy by ratio); an
                            upper bound on the 0/1 optimum
* knapsack_branch_bound  – exact depth-first branch & bound that prunes
                            with the LP bound; independent of W, so it also
                            handles real-valued weights
"""
from __future__ import annotations

from typing import List, Sequence, Tuple


def knapsack_dp(values: Sequence[float], weights: Sequence[int], capacity: int) -> Tuple[float, List[int]]:
    n = len(values)
    if any(int(w) != w or w < 0 for w in weights):
        raise ValueError("DP requires non-negative integer weights")
    # best[i][c] = best value using items[:i] with capacity c
    best = [[0.0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        v, w = values[i - 1], int(weights[i - 1])
        prev, row = best[i - 1], best[i]
        for c in range(capacity + 1):
            row[c] = prev[c]
            if w <= c and prev[c - w] + v > row[c]:
                row[c] = prev[c - w] + v
    chosen = []
    c = capacity
    for i in range(n, 0, -1):
        if best[i][c] != best[i - 1][c]:
            chosen.append(i - 1)
            c -= int(weights[i - 1])
    return best[n][capacity], sorted(chosen)


def fractional_bound(values: Sequence[float], weights: Sequence[float], capacity: float) -> float:
    order = sorted(range(len(values)), key=lambda i: values[i] / weights[i] if weights[i] else float("inf"),
                   reverse=True)
    total, room = 0.0, capacity
    for i in order:
        if weights[i] <= room:
            total += values[i]
            room -= weights[i]
        else:
            total += values[i] * room / weights[i]
            break
    return total


def knapsack_branch_bound(values: Sequence[float], weights: Sequence[float],
                          capacity: float) -> Tuple[float, List[int], int]:
    """Returns (optimum, chosen items, number of explored nodes)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i] / weights[i] if weights[i] else float("inf"),
                   reverse=True)
    v = [values[i] for i in order]
    w = [weights[i] for i in order]

    def bound(k: int, cur_v: float, room: float) -> float:
        for i in range(k, n):
            if w[i] <= room:
                cur_v += v[i]
                room -= w[i]
            else:
                return cur_v + v[i] * room / w[i]
        return cur_v

    best_val, best_set = 0.0, []
    nodes = 0
    stack = [(0, 0.0, capacity, [])]
    while stack:
        k, cur_v, room, taken = stack.pop()
        nodes += 1
        if cur_v > best_val:
            best_val, best_set = cur_v, taken
        if k == n or bound(k, cur_v, room) <= best_val + 1e-12:
            continue  # prune: even the LP bound cannot beat the incumbent
        stack.append((k + 1, cur_v, room, taken))           # skip item k
        if w[k] <= room:                                     # take item k (explored first)
            stack.append((k + 1, cur_v + v[k], room - w[k], taken + [k]))
    return best_val, sorted(order[i] for i in best_set), nodes
