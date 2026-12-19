from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from core.data_loader import RoadEdge


@dataclass(frozen=True)
class ShortestPathResult:
    algorithm: str
    source: str
    distances: Dict[str, float]
    paths: Dict[str, List[str]]
    reachable: Set[str]
    unreachable: List[str]


def _reconstruct_paths(
    source: str,
    nodes: List[str],
    dist: Dict[str, float],
    prev: Dict[str, str | None],
) -> Dict[str, List[str]]:
    paths: Dict[str, List[str]] = {}
    for node in nodes:
        if math.isinf(dist[node]):
            paths[node] = []
            continue
        path: List[str] = []
        curr: str | None = node
        while curr is not None:
            path.append(curr)
            curr = prev[curr]
        path.reverse()
        paths[node] = path
    return paths


def _validate_open_edges(adj: Dict[str, List[RoadEdge]]) -> None:
    for src, edges in adj.items():
        for edge in edges:
            if edge.status == "open" and edge.distance_km < 0:
                raise ValueError(f"Negative open road distance on {src} -> {edge.to_id}: {edge.distance_km}")


def dijkstra_linear(
    adj: Dict[str, List[RoadEdge]],
    source: str = "D0",
    extra_blocked: Set[Tuple[str, str]] | None = None,
) -> ShortestPathResult:
    """Dijkstra with linear scan over unvisited nodes: O(V^2 + E)."""
    if source not in adj:
        raise ValueError(f"Unknown source location '{source}'")
    _validate_open_edges(adj)

    blocked = extra_blocked or set()
    nodes = sorted(adj.keys())
    dist: Dict[str, float] = {n: math.inf for n in nodes}
    prev: Dict[str, str | None] = {n: None for n in nodes}
    visited: Set[str] = set()
    dist[source] = 0.0

    while len(visited) < len(nodes):
        u: str | None = None
        best = math.inf
        for n in nodes:
            if n not in visited and dist[n] < best:
                best = dist[n]
                u = n
        if u is None:
            break
        visited.add(u)

        for edge in adj[u]:
            if edge.status != "open":
                continue
            if (u, edge.to_id) in blocked or (edge.to_id, u) in blocked:
                continue
            alt = dist[u] + edge.distance_km
            if alt < dist[edge.to_id]:
                dist[edge.to_id] = alt
                prev[edge.to_id] = u

    reachable = {n for n in nodes if not math.isinf(dist[n])}
    unreachable = [n for n in nodes if n != source and n not in reachable]
    paths = _reconstruct_paths(source, nodes, dist, prev)
    return ShortestPathResult("dijkstra_linear", source, dist, paths, reachable, unreachable)


def dijkstra_heap(
    adj: Dict[str, List[RoadEdge]],
    source: str = "D0",
    extra_blocked: Set[Tuple[str, str]] | None = None,
) -> ShortestPathResult:
    """Dijkstra with binary min-heap: O((V + E) log V)."""
    if source not in adj:
        raise ValueError(f"Unknown source location '{source}'")
    _validate_open_edges(adj)

    blocked = extra_blocked or set()
    nodes = sorted(adj.keys())
    dist: Dict[str, float] = {n: math.inf for n in nodes}
    prev: Dict[str, str | None] = {n: None for n in nodes}
    dist[source] = 0.0

    pq: List[Tuple[float, str]] = [(0.0, source)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u]:
            continue
        for edge in adj[u]:
            if edge.status != "open":
                continue
            if (u, edge.to_id) in blocked or (edge.to_id, u) in blocked:
                continue
            alt = d_u + edge.distance_km
            if alt < dist[edge.to_id]:
                dist[edge.to_id] = alt
                prev[edge.to_id] = u
                heapq.heappush(pq, (alt, edge.to_id))

    reachable = {n for n in nodes if not math.isinf(dist[n])}
    unreachable = [n for n in nodes if n != source and n not in reachable]
    paths = _reconstruct_paths(source, nodes, dist, prev)
    return ShortestPathResult("dijkstra_heap", source, dist, paths, reachable, unreachable)