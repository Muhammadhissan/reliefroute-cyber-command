import csv
import math
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def generate(seed: int = 42) -> None:
    rng = random.Random(seed)

    locations = [("D0", "Central Depot", 0.0, 0.0)]
    for i in range(1, 13):
        angle = (2 * math.pi * (i - 1)) / 12 + rng.uniform(-0.15, 0.15)
        radius = rng.uniform(12.0, 55.0)
        x = round(radius * math.cos(angle), 2)
        y = round(radius * math.sin(angle), 2)
        locations.append((f"C{i}", f"Relief Camp {i}", x, y))

    loc_coords = {loc_id: (x, y) for loc_id, _, x, y in locations}
    ids = [loc_id for loc_id, _, _, _ in locations]

    edges = set()
    for i in range(1, len(ids)):
        u = ids[i]
        v = ids[rng.randrange(0, i)]
        edges.add(tuple(sorted((u, v))))

    while len(edges) < 32:
        u, v = rng.sample(ids, 2)
        edges.add(tuple(sorted((u, v))))

    edge_list = sorted(edges)
    flooded_edges = set(rng.sample(edge_list, 4))

    roads = []
    for u, v in edge_list:
        ux, uy = loc_coords[u]
        vx, vy = loc_coords[v]
        dist = round(math.hypot(ux - vx, uy - vy) * rng.uniform(1.05, 1.35), 2)
        status = "flooded" if (u, v) in flooded_edges else "open"
        roads.append((u, v, dist, status))

    items = ["Water", "Medical Kits", "Food Rations", "Blankets", "Generators", "Hygiene Packs"]
    requests = []
    for r_id in range(1, 61):
        camp_id = f"C{rng.randint(1, 12)}"
        item = rng.choice(items)
        weight_kg = rng.randint(25, 240)
        severity = rng.randint(1, 5)
        people = rng.randint(20, 350)
        hours_waiting = rng.randint(1, 72)
        requests.append((r_id, camp_id, item, weight_kg, severity, people, hours_waiting))

    with (BASE_DIR / "locations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["location_id", "name", "x_km", "y_km"])
        writer.writerows(locations)

    with (BASE_DIR / "roads.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["from_id", "to_id", "distance_km", "status"])
        writer.writerows(roads)

    with (BASE_DIR / "requests.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "request_id", "camp_id", "item", "weight_kg",
            "severity", "people", "hours_waiting"
        ])
        writer.writerows(requests)


if __name__ == "__main__":
    generate(42)
    print("Generated locations.csv, roads.csv, and requests.csv (seed=42).")