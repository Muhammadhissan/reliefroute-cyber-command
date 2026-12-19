from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class Location:
    location_id: str
    name: str
    x_km: float
    y_km: float


@dataclass(frozen=True)
class RoadEdge:
    to_id: str
    distance_km: float
    status: str  # "open" or "flooded"


@dataclass(frozen=True)
class ReliefRequest:
    request_id: int
    camp_id: str
    item: str
    weight_kg: int
    severity: int
    people: int
    hours_waiting: int


@dataclass
class DatasetBundle:
    locations: Dict[str, Location]
    adj: Dict[str, List[RoadEdge]]
    requests: List[ReliefRequest]
    rejected_rows: List[str]


def _parse_int(value: str, field: str, row_num: int, min_val: int | None = None, max_val: int | None = None) -> int:
    num = int((value or "").strip())
    if min_val is not None and num < min_val:
        raise ValueError(f"row {row_num}: {field}={num} < {min_val}")
    if max_val is not None and num > max_val:
        raise ValueError(f"row {row_num}: {field}={num} > {max_val}")
    return num


def _parse_float(value: str, field: str, row_num: int, min_val: float | None = None) -> float:
    num = float((value or "").strip())
    if min_val is not None and num < min_val:
        raise ValueError(f"row {row_num}: {field}={num} < {min_val}")
    return num


def load_dataset(data_dir: str | Path) -> DatasetBundle:
    base = Path(data_dir)
    rejected: List[str] = []
    locations: Dict[str, Location] = {}

    with (base / "locations.csv").open("r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f), start=2):
            try:
                loc_id = (row.get("location_id") or "").strip()
                name = (row.get("name") or "").strip()
                if not loc_id or not name:
                    raise ValueError(f"row {idx}: missing location_id or name")
                x_km = _parse_float(row.get("x_km", ""), "x_km", idx)
                y_km = _parse_float(row.get("y_km", ""), "y_km", idx)
                if loc_id in locations:
                    raise ValueError(f"row {idx}: duplicate location_id '{loc_id}'")
                locations[loc_id] = Location(loc_id, name, x_km, y_km)
            except Exception as exc:
                rejected.append(f"locations.csv {exc}")

    if "D0" not in locations:
        raise ValueError("Dataset must contain depot 'D0' in locations.csv.")

    adj: Dict[str, List[RoadEdge]] = {loc_id: [] for loc_id in locations}

    with (base / "roads.csv").open("r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f), start=2):
            try:
                src = (row.get("from_id") or "").strip()
                dst = (row.get("to_id") or "").strip()
                status = (row.get("status") or "").strip().lower()
                if src not in locations or dst not in locations:
                    raise ValueError(f"row {idx}: unknown endpoint '{src}' -> '{dst}'")
                if src == dst:
                    raise ValueError(f"row {idx}: self-loop on '{src}'")
                if status not in {"open", "flooded"}:
                    raise ValueError(f"row {idx}: invalid status '{status}'")
                dist = _parse_float(row.get("distance_km", ""), "distance_km", idx, min_val=0.0)
                adj[src].append(RoadEdge(dst, dist, status))
                adj[dst].append(RoadEdge(src, dist, status))
            except Exception as exc:
                rejected.append(f"roads.csv {exc}")

    requests: List[ReliefRequest] = []
    seen_req_ids = set()
    with (base / "requests.csv").open("r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f), start=2):
            try:
                req_id = _parse_int(row.get("request_id", ""), "request_id", idx, min_val=1)
                if req_id in seen_req_ids:
                    raise ValueError(f"row {idx}: duplicate request_id {req_id}")
                camp_id = (row.get("camp_id") or "").strip()
                if camp_id not in locations or camp_id == "D0":
                    raise ValueError(f"row {idx}: invalid camp_id '{camp_id}'")
                item = (row.get("item") or "").strip()
                if not item:
                    raise ValueError(f"row {idx}: empty item")
                weight_kg = _parse_int(row.get("weight_kg", ""), "weight_kg", idx, min_val=1)
                severity = _parse_int(row.get("severity", ""), "severity", idx, min_val=1, max_val=5)
                people = _parse_int(row.get("people", ""), "people", idx, min_val=1)
                hours_waiting = _parse_int(row.get("hours_waiting", ""), "hours_waiting", idx, min_val=0)
                seen_req_ids.add(req_id)
                requests.append(
                    ReliefRequest(req_id, camp_id, item, weight_kg, severity, people, hours_waiting)
                )
            except Exception as exc:
                rejected.append(f"requests.csv {exc}")

    return DatasetBundle(locations=locations, adj=adj, requests=requests, rejected_rows=rejected)