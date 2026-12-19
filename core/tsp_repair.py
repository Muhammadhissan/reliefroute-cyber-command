from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Sequence, Tuple

from core.data_loader import ReliefRequest
from core.knapsack import KnapsackResult, knapsack_dp
from core.routing import ShortestPathResult, dijkstra_heap
from core.sorting import compute_urgency


@dataclass(frozen=True)
class TourResult:
    method: str
    order: List[str]  # e.g. ["D0", "C2", "C5", "D0"]
    total_distance: float
    within_fuel: bool
    exact_limit_applied: bool


@dataclass(frozen=True)
class PlanResult:
    tour: TourResult
    load: KnapsackResult
    removed_camps: List[str]
    leftover_requests: List[ReliefRequest]
    repair_steps: List[str]
    repaired: bool


def _pair_distance(
    a: str,
    b: str,
    sp_cache: Dict[str, ShortestPathResult],
    adj: Dict,
) -> float:
    if a == b:
        return 0.0
    if a not in sp_cache:
        sp_cache[a] = dijkstra_heap(adj, a)
    return sp_cache[a].distances.get(b, math.inf)


def tsp_brute_force(
    stops: Sequence[str],
    adj: Dict,
    depot: str = "D0",
    max_stops: int = 9,
) -> TourResult:
    """Exact TSP by permutations for small stop sets (default cap: 9)."""
    unique_stops = [s for s in stops if s != depot]
    if len(unique_stops) > max_stops:
        raise ValueError(f"Brute-force TSP limited to {max_stops} stops (got {len(unique_stops)})")
    if not unique_stops:
        return TourResult("tsp_brute_force", [depot, depot], 0.0, True, True)

    cache: Dict[str, ShortestPathResult] = {}
    best_dist = math.inf
    best_order: List[str] = [depot, depot]

    for perm in permutations(unique_stops):
        order = [depot, *perm, depot]
        dist = 0.0
        ok = True
        for i in range(len(order) - 1):
            d = _pair_distance(order[i], order[i + 1], cache, adj)
            if math.isinf(d):
                ok = False
                break
            dist += d
        if ok and dist < best_dist:
            best_dist = dist
            best_order = order

    return TourResult("tsp_brute_force", best_order, best_dist, True, True)


def tsp_held_karp(
    stops: Sequence[str],
    adj: Dict,
    depot: str = "D0",
    max_stops: int = 12,
) -> TourResult:
    """Exact TSP using Held-Karp DP: O(n^2 * 2^n), with explicit size limit."""
    unique_stops = [s for s in stops if s != depot]
    if len(unique_stops) > max_stops:
        raise ValueError(f"Held-Karp limited to {max_stops} stops (got {len(unique_stops)})")
    n = len(unique_stops)
    if n == 0:
        return TourResult("held_karp", [depot, depot], 0.0, True, True)

    cache: Dict[str, ShortestPathResult] = {}
    dist_from_depot = [_pair_distance(depot, s, cache, adj) for s in unique_stops]
    dist_to_depot = [_pair_distance(s, depot, cache, adj) for s in unique_stops]
    mat = [
        [_pair_distance(u, v, cache, adj) for v in unique_stops]
        for u in unique_stops
    ]

    dp: Dict[Tuple[int, int], Tuple[float, int]] = {}
    for i in range(n):
        if not math.isinf(dist_from_depot[i]):
            dp[(1 << i, i)] = (dist_from_depot[i], -1)

    full_mask = (1 << n) - 1
    for mask in range(1, full_mask + 1):
        for last in range(n):
            if not (mask & (1 << last)):
                continue
            cur = dp.get((mask, last))
            if cur is None:
                continue
            cur_cost, _ = cur
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                edge_cost = mat[last][nxt]
                if math.isinf(edge_cost):
                    continue
                new_mask = mask | (1 << nxt)
                new_cost = cur_cost + edge_cost
                prev_best = dp.get((new_mask, nxt))
                if prev_best is None or new_cost < prev_best[0]:
                    dp[(new_mask, nxt)] = (new_cost, last)

    best_cost = math.inf
    best_last = -1
    for last in range(n):
        cur = dp.get((full_mask, last))
        if cur is None or math.isinf(dist_to_depot[last]):
            continue
        total = cur[0] + dist_to_depot[last]
        if total < best_cost:
            best_cost = total
            best_last = last

    if best_last == -1:
        return TourResult("held_karp", [depot, depot], math.inf, False, True)

    rev_idxs: List[int] = []
    mask = full_mask
    curr = best_last
    while curr != -1:
        rev_idxs.append(curr)
        _, prev_idx = dp[(mask, curr)]
        mask &= ~(1 << curr)
        curr = prev_idx
    rev_idxs.reverse()

    order = [depot] + [unique_stops[i] for i in rev_idxs] + [depot]
    return TourResult("held_karp", order, best_cost, True, True)


def tsp_nearest_neighbor(
    stops: Sequence[str],
    adj: Dict,
    depot: str = "D0",
) -> TourResult:
    """Heuristic TSP: repeatedly visit closest unvisited camp."""
    remaining = {s for s in stops if s != depot}
    if not remaining:
        return TourResult("nearest_neighbor", [depot, depot], 0.0, True, False)

    cache: Dict[str, ShortestPathResult] = {}
    curr = depot
    order = [depot]
    total_dist = 0.0

    while remaining:
        best_next = None
        best_d = math.inf
        for cand in sorted(remaining):
            d = _pair_distance(curr, cand, cache, adj)
            if d < best_d:
                best_d = d
                best_next = cand
        if best_next is None or math.isinf(best_d):
            return TourResult("nearest_neighbor", order + [depot], math.inf, False, False)
        order.append(best_next)
        total_dist += best_d
        remaining.remove(best_next)
        curr = best_next

    back = _pair_distance(curr, depot, cache, adj)
    order.append(depot)
    total_dist += back
    return TourResult("nearest_neighbor", order, total_dist, not math.isinf(back), False)


def two_opt_improve(order: Sequence[str], adj: Dict, depot: str = "D0") -> TourResult:
    """Optional 2-opt local improvement on inner stops."""
    inner = [s for s in order if s != depot]
    if len(inner) < 4:
        cache: Dict[str, ShortestPathResult] = {}
        full = [depot, *inner, depot]
        dist = sum(_pair_distance(full[i], full[i + 1], cache, adj) for i in range(len(full) - 1))
        return TourResult("nearest_neighbor+2opt", full, dist, not math.isinf(dist), False)

    cache = {}

    def route_cost(seq: List[str]) -> float:
        full = [depot, *seq, depot]
        return sum(_pair_distance(full[i], full[i + 1], cache, adj) for i in range(len(full) - 1))

    best = list(inner)
    best_cost = route_cost(best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                cand_cost = route_cost(cand)
                if cand_cost + 1e-9 < best_cost:
                    best = cand
                    best_cost = cand_cost
                    improved = True

    full = [depot, *best, depot]
    return TourResult("nearest_neighbor+2opt", full, best_cost, not math.isinf(best_cost), False)


def plan_and_repair(
    all_requests: Sequence[ReliefRequest],
    initial_load: KnapsackResult,
    adj: Dict,
    capacity: int,
    fuel_range_km: float,
    method: str = "held_karp",
    w_hours: int = 5,
    held_karp_limit: int = 12,
    depot: str = "D0",
) -> PlanResult:
    """Order stops and, if fuel is exceeded, drop lowest-urgency-density camp and reload DP."""
    req_by_id = {r.request_id: r for r in all_requests}
    active_ids = list(initial_load.selected_ids)
    removed_camps: List[str] = []
    repair_steps: List[str] = []

    def solve_tour(camps: List[str]) -> TourResult:
        if method == "held_karp" and len(camps) <= held_karp_limit:
            tour = tsp_held_karp(camps, adj, depot=depot, max_stops=held_karp_limit)
        elif method == "two_opt":
            tour = two_opt_improve(tsp_nearest_neighbor(camps, adj, depot=depot).order, adj, depot=depot)
        else:
            tour = tsp_nearest_neighbor(camps, adj, depot=depot)
        return TourResult(
            tour.method,
            tour.order,
            tour.total_distance,
            tour.total_distance <= fuel_range_km,
            tour.exact_limit_applied,
        )

    active_camps = sorted({req_by_id[rid].camp_id for rid in active_ids})
    tour = solve_tour(active_camps)
    repaired = False

    while active_ids and (math.isinf(tour.total_distance) or tour.total_distance > fuel_range_km):
        camp_urgency: Dict[str, int] = {}
        for rid in active_ids:
            req = req_by_id[rid]
            camp_urgency[req.camp_id] = camp_urgency.get(req.camp_id, 0) + compute_urgency(req, w_hours)

        if not camp_urgency:
            break

        drop_camp = min(camp_urgency.keys(), key=lambda c: (camp_urgency[c], c))
        removed_camps.append(drop_camp)
        kept_requests = [req_by_id[rid] for rid in active_ids if req_by_id[rid].camp_id != drop_camp]
        reloaded = knapsack_dp(kept_requests, capacity, w_hours=w_hours)
        active_ids = list(reloaded.selected_ids)
        repair_steps.append(
            f"Dropped {drop_camp} (dist={tour.total_distance:.1f} > {fuel_range_km:.1f} km); reloaded DP -> {len(active_ids)} requests."
        )
        repaired = True

        active_camps = sorted({req_by_id[rid].camp_id for rid in active_ids})
        tour = solve_tour(active_camps)

    final_selected = set(active_ids)
    final_requests = [req_by_id[rid] for rid in active_ids]
    final_load = KnapsackResult(
        method=f"{initial_load.method}+repaired" if repaired else initial_load.method,
        selected_ids=sorted(active_ids),
        total_urgency=sum(compute_urgency(r, w_hours) for r in final_requests),
        total_weight=sum(r.weight_kg for r in final_requests),
    )
    leftover = [r for r in all_requests if r.request_id not in final_selected]

    return PlanResult(
        tour=tour,
        load=final_load,
        removed_camps=removed_camps,
        leftover_requests=leftover,
        repair_steps=repair_steps,
        repaired=repaired,
    )