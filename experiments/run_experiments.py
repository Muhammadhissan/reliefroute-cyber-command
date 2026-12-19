from __future__ import annotations

import csv
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

from core.data_loader import ReliefRequest, load_dataset
from core.knapsack import knapsack_brute_force, knapsack_dp, knapsack_greedy
from core.routing import RoadEdge, dijkstra_heap, dijkstra_linear
from core.sorting import compute_urgency, default_request_key, merge_sort, quick_sort
from core.tsp_repair import tsp_brute_force, tsp_held_karp, tsp_nearest_neighbor

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments" / "results"


def median_time_ms(fn: Callable[[], object], repeats: int = 3) -> float:
    samples: List[float] = []
    for _ in range(max(3, repeats)):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def make_synthetic_requests(n: int, rng: random.Random) -> List[ReliefRequest]:
    items = ["Water", "Medical Kits", "Food Rations", "Blankets"]
    return [
        ReliefRequest(
            request_id=i + 1,
            camp_id=f"C{(i % 12) + 1}",
            item=items[i % len(items)],
            weight_kg=rng.randint(20, 220),
            severity=rng.randint(1, 5),
            people=rng.randint(15, 300),
            hours_waiting=rng.randint(0, 72),
        )
        for i in range(n)
    ]


def make_synthetic_graph(n_nodes: int, rng: random.Random) -> Dict[str, List[RoadEdge]]:
    nodes = [f"N{i}" for i in range(n_nodes)]
    adj: Dict[str, List[RoadEdge]] = {n: [] for n in nodes}
    for i in range(1, n_nodes):
        u = nodes[i]
        v = nodes[rng.randrange(0, i)]
        d = round(rng.uniform(2.0, 40.0), 2)
        adj[u].append(RoadEdge(v, d, "open"))
        adj[v].append(RoadEdge(u, d, "open"))
    extra = min(n_nodes * 2, 4000)
    for _ in range(extra):
        u, v = rng.sample(nodes, 2)
        d = round(rng.uniform(2.0, 40.0), 2)
        adj[u].append(RoadEdge(v, d, "open"))
        adj[v].append(RoadEdge(u, d, "open"))
    return adj


def write_csv(filename: str, fieldnames: List[str], rows: List[Dict[str, object]]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_all() -> None:
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    rng = random.Random(42)

    # 1. Merge sort vs Quick sort (random lists, n=1000..32000)
    sort_rows = []
    for n in [1000, 2000, 4000, 8000, 16000, 32000]:
        reqs = make_synthetic_requests(n, rng)
        t_merge = median_time_ms(lambda: merge_sort(reqs, key=default_request_key))
        t_quick = median_time_ms(
            lambda: quick_sort(reqs, key=default_request_key, pivot_mode="random", rng=random.Random(42))
        )
        sort_rows.append({"n": n, "merge_ms": round(t_merge, 3), "quick_random_ms": round(t_quick, 3)})
    write_csv("sort_benchmark.csv", ["n", "merge_ms", "quick_random_ms"], sort_rows)

    # 2. Quick sort pivot choice (sorted lists, n=500..4000)
    pivot_rows = []
    for n in [500, 1000, 2000, 4000]:
        reqs = merge_sort(make_synthetic_requests(n, rng), key=default_request_key)
        try:
            t_first: object = round(
                median_time_ms(lambda: quick_sort(reqs, key=default_request_key, pivot_mode="first")),
                3,
            )
        except RecursionError:
            t_first = "recursion_limit"
        t_rand = median_time_ms(
            lambda: quick_sort(reqs, key=default_request_key, pivot_mode="random", rng=random.Random(42))
        )
        pivot_rows.append({"n": n, "first_pivot_ms": t_first, "random_pivot_ms": round(t_rand, 3)})
    write_csv("pivot_benchmark.csv", ["n", "first_pivot_ms", "random_pivot_ms"], pivot_rows)

    # 3. Knapsack methods (10..22 items; capacities 500..8000)
    knap_rows = []
    for n, cap in [(10, 500), (14, 1500), (18, 4000), (22, 8000)]:
        reqs = make_synthetic_requests(n, rng)
        t_dp = median_time_ms(lambda: knapsack_dp(reqs, cap))
        t_gr = median_time_ms(lambda: knapsack_greedy(reqs, cap))
        t_bf = median_time_ms(lambda: knapsack_brute_force(reqs, cap, max_items=22)) if n <= 16 else math.nan
        knap_rows.append({
            "n": n,
            "capacity": cap,
            "dp_ms": round(t_dp, 3),
            "greedy_ms": round(t_gr, 3),
            "brute_force_ms": "skip>16" if math.isnan(t_bf) else round(t_bf, 3),
        })
    write_csv("knapsack_benchmark.csv", ["n", "capacity", "dp_ms", "greedy_ms", "brute_force_ms"], knap_rows)

    # 4. Greedy quality (100 random instances)
    ratios = []
    for _ in range(100):
        reqs = make_synthetic_requests(12, rng)
        cap = rng.randint(250, 900)
        opt = knapsack_dp(reqs, cap).total_urgency
        gr = knapsack_greedy(reqs, cap).total_urgency
        ratios.append(100.0 if opt == 0 else (gr / opt) * 100.0)
    write_csv(
        "greedy_quality.csv",
        ["instances", "mean_pct_of_opt", "min_pct_of_opt", "median_pct_of_opt"],
        [{
            "instances": 100,
            "mean_pct_of_opt": round(statistics.mean(ratios), 2),
            "min_pct_of_opt": round(min(ratios), 2),
            "median_pct_of_opt": round(statistics.median(ratios), 2),
        }],
    )

    # 5. Dijkstra linear vs heap (250..4000 locations)
    dijk_rows = []
    for n_nodes in [250, 500, 1000, 2000, 4000]:
        adj = make_synthetic_graph(n_nodes, rng)
        t_lin = median_time_ms(lambda: dijkstra_linear(adj, "N0"))
        t_heap = median_time_ms(lambda: dijkstra_heap(adj, "N0"))
        dijk_rows.append({"nodes": n_nodes, "linear_ms": round(t_lin, 3), "heap_ms": round(t_heap, 3)})
    write_csv("dijkstra_benchmark.csv", ["nodes", "linear_ms", "heap_ms"], dijk_rows)

    # 6. Tour methods on base dataset (4..14 stops; brute force up to 9)
    bundle = load_dataset(ROOT / "Data")
    all_camps = [f"C{i}" for i in range(1, 13)]
    tour_rows = []
    for k in [4, 6, 8, 9, 11]:
        subset = all_camps[:k]
        hk = tsp_held_karp(subset, bundle.adj, depot="D0", max_stops=12)
        nn = tsp_nearest_neighbor(subset, bundle.adj, depot="D0")
        bf_dist = tsp_brute_force(subset, bundle.adj, depot="D0", max_stops=9).total_distance if k <= 9 else math.nan
        tour_rows.append({
            "stops": k,
            "brute_force_km": "skip>9" if math.isnan(bf_dist) else round(bf_dist, 2),
            "held_karp_km": round(hk.total_distance, 2),
            "nearest_neighbor_km": round(nn.total_distance, 2),
            "nn_extra_km": round(nn.total_distance - hk.total_distance, 2),
        })
    write_csv("tour_benchmark.csv", ["stops", "brute_force_km", "held_karp_km", "nearest_neighbor_km", "nn_extra_km"], tour_rows)

    # 7. Edge cases: zero capacity & cut-off camp
    zero_cap = knapsack_dp(bundle.requests, 0)
    blocked_adj = {k: list(v) for k, v in bundle.adj.items()}
    blocked_adj["C12"] = []
    for edges in blocked_adj.values():
        edges[:] = [e for e in edges if e.to_id != "C12"]
    cutoff = dijkstra_heap(blocked_adj, "D0")
    write_csv(
        "edge_cases.csv",
        ["case", "detail"],
        [
            {"case": "zero_capacity_dp", "detail": f"urgency={zero_cap.total_urgency}, weight={zero_cap.total_weight}"},
            {"case": "cutoff_camp_C12", "detail": f"unreachable={cutoff.unreachable}"},
        ],
    )

    print(f"Wrote experiment CSVs to {OUT_DIR}")


if __name__ == "__main__":
    run_all()