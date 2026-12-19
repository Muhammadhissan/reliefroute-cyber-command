from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

from core.data_loader import ReliefRequest
from core.sorting import compute_urgency


@dataclass(frozen=True)
class KnapsackResult:
    method: str
    selected_ids: List[int]
    total_urgency: int
    total_weight: int


def knapsack_brute_force(
    requests: Sequence[ReliefRequest],
    capacity: int,
    w_hours: int = 5,
    max_items: int = 20,
) -> KnapsackResult:
    """Exact 0/1 knapsack for small inputs only; raises if len(requests) > max_items."""
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    if len(requests) > max_items:
        raise ValueError(f"Brute force limited to {max_items} items (got {len(requests)})")

    best_urgency = 0
    best_weight = 0
    best_ids: List[int] = []

    urgencies = [compute_urgency(r, w_hours) for r in requests]
    n = len(requests)

    for r in range(1, n + 1):
        for idxs in combinations(range(n), r):
            w = sum(requests[i].weight_kg for i in idxs)
            if w <= capacity:
                u = sum(urgencies[i] for i in idxs)
                ids = sorted(requests[i].request_id for i in idxs)
                if (u > best_urgency) or (u == best_urgency and ids < best_ids):
                    best_urgency = u
                    best_weight = w
                    best_ids = ids

    return KnapsackResult("brute_force", best_ids, best_urgency, best_weight)


def knapsack_greedy(
    requests: Sequence[ReliefRequest],
    capacity: int,
    w_hours: int = 5,
) -> KnapsackResult:
    """Greedy 0/1 knapsack by urgency per kg (not guaranteed optimal)."""
    if capacity < 0:
        raise ValueError("capacity must be non-negative")

    ranked = sorted(
        requests,
        key=lambda r: (
            -(compute_urgency(r, w_hours) / max(1, r.weight_kg)),
            -compute_urgency(r, w_hours),
            r.request_id,
        ),
    )

    total_w = 0
    total_u = 0
    chosen: List[int] = []
    for req in ranked:
        if total_w + req.weight_kg <= capacity:
            chosen.append(req.request_id)
            total_w += req.weight_kg
            total_u += compute_urgency(req, w_hours)

    return KnapsackResult("greedy", sorted(chosen), total_u, total_w)


def knapsack_dp(
    requests: Sequence[ReliefRequest],
    capacity: int,
    w_hours: int = 5,
) -> KnapsackResult:
    """0/1 knapsack DP with item recovery. Time: O(n * W) pseudo-polynomial."""
    if capacity < 0:
        raise ValueError("capacity must be non-negative")

    n = len(requests)
    values = [compute_urgency(r, w_hours) for r in requests]
    weights = [r.weight_kg for r in requests]

    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wi = weights[i - 1]
        vi = values[i - 1]
        for cap in range(capacity + 1):
            best = dp[i - 1][cap]
            if wi <= cap:
                cand = dp[i - 1][cap - wi] + vi
                if cand > best:
                    best = cand
            dp[i][cap] = best

    chosen: List[int] = []
    cap = capacity
    for i in range(n, 0, -1):
        if dp[i][cap] != dp[i - 1][cap]:
            chosen.append(requests[i - 1].request_id)
            cap -= weights[i - 1]

    total_w = capacity - cap
    return KnapsackResult("dp", sorted(chosen), dp[n][capacity], total_w)


def greedy_counterexample() -> Dict[str, object]:
    """Small example showing greedy urgency/kg fails while DP/brute-force is optimal."""
    sample = [
        ReliefRequest(1, "C1", "HeavyGen", 60, 5, 100, 0),   # urgency=500, ratio=8.33
        ReliefRequest(2, "C2", "MedA", 50, 4, 100, 0),       # urgency=400, ratio=8.00
        ReliefRequest(3, "C3", "MedB", 50, 4, 100, 0),       # urgency=400, ratio=8.00
    ]
    cap = 100
    g = knapsack_greedy(sample, cap, w_hours=0)
    opt = knapsack_dp(sample, cap, w_hours=0)
    return {"capacity": cap, "greedy": g, "optimal_dp": opt}