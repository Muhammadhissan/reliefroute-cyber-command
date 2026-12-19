from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

from flask import Flask, render_template_string, request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data_loader import load_dataset
from core.knapsack import knapsack_dp, knapsack_greedy
from core.routing import dijkstra_heap, dijkstra_linear
from core.sorting import compute_urgency, default_request_key, merge_sort, quick_sort
from core.tsp_repair import plan_and_repair, tsp_held_karp, tsp_nearest_neighbor

app = Flask(__name__)

DISCLAIMER = "This tool is for education only. Do not use it to direct a real relief operation."

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RELIEFROUTE // Cyber Command UI</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Orbitron:wght@600;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #060a12; --panel: #0c1422; --border: #1b3352;
      --cyan: #00f0ff; --green: #00ff9d; --amber: #ffb020; --red: #ff3b5c;
      --text: #dce9f7; --muted: #7b93b0;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at 15% 10%, rgba(0,240,255,0.09), transparent 42%),
        radial-gradient(circle at 85% 80%, rgba(0,255,157,0.06), transparent 45%),
        linear-gradient(rgba(0,240,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,240,255,0.03) 1px, transparent 1px),
        var(--bg);
      background-size: auto, auto, 28px 28px, 28px 28px, auto;
      color: var(--text); font-family: 'JetBrains Mono', monospace; padding: 20px;
    }
    .wrap { max-width: 1320px; margin: 0 auto; }
    .banner { border: 1px solid rgba(255,176,32,0.5); background: rgba(255,176,32,0.09); color: var(--amber); padding: 10px 14px; border-radius: 6px; margin-bottom: 16px; font-size: 0.88rem; }
    .topbar { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
    h1 { font-family: 'Orbitron', sans-serif; letter-spacing: 2px; margin: 0; color: var(--cyan); text-shadow: 0 0 18px rgba(0,240,255,0.35); }
    .sub { color: var(--muted); font-size: 0.84rem; }
    .grid { display: grid; grid-template-columns: 325px 1fr; gap: 16px; }
    .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
    label { display: block; font-size: 0.76rem; color: var(--muted); margin-top: 10px; }
    input, select, button { width: 100%; margin-top: 4px; padding: 8px 10px; border-radius: 5px; border: 1px solid var(--border); background: #070d17; color: var(--text); font-family: 'JetBrains Mono', monospace; }
    button.primary { margin-top: 14px; background: linear-gradient(90deg, rgba(0,240,255,0.22), rgba(0,255,157,0.22)); border-color: var(--cyan); color: var(--cyan); font-family: 'Orbitron', sans-serif; font-weight: 700; cursor: pointer; }
    .btn-row { display: flex; gap: 8px; margin-top: 10px; }
    .btn-mini { width: auto; padding: 5px 10px; font-size: 0.75rem; background: #08111f; border-color: var(--border); color: var(--cyan); cursor: pointer; }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
    .kpi { border: 1px solid var(--border); background: #08101c; border-radius: 6px; padding: 10px; }
    .kpi .v { font-size: 1.25rem; color: var(--green); font-weight: 700; }
    .kpi .k { font-size: 0.72rem; color: var(--muted); }
    .error { border: 1px solid var(--red); background: rgba(255,59,92,0.12); color: #ff94a8; padding: 10px; border-radius: 6px; margin-bottom: 12px; }
    .map-box { position: relative; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; background: #070d16; }
    canvas { width: 100%; height: 410px; background: #050911; display: block; }
    .hud-card { position: absolute; top: 12px; right: 12px; min-width: 195px; padding: 10px 12px; border-radius: 6px; background: rgba(7, 15, 28, 0.88); border: 1px solid rgba(0, 240, 255, 0.35); font-size: 0.74rem; line-height: 1.55; pointer-events: none; }
    .hud-title { color: var(--cyan); font-weight: 700; }
    .tooltip { position: absolute; pointer-events: none; display: none; background: rgba(7, 15, 28, 0.94); border: 1px solid var(--cyan); color: var(--text); padding: 6px 9px; border-radius: 5px; font-size: 0.75rem; z-index: 10; white-space: nowrap; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.75rem; color: var(--muted); margin-top: 8px; align-items: center; }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }
    .bar-wrap { width: 100%; height: 8px; background: #070d17; border-radius: 4px; overflow: hidden; margin-top: 3px; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--green)); }
    table { width: 100%; border-collapse: collapse; font-size: 0.8rem; margin-top: 8px; }
    th, td { border-bottom: 1px solid rgba(27,51,82,0.7); padding: 7px 6px; text-align: left; }
    th { color: var(--cyan); }
    .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
    .tag-red { color: var(--red); }
    .tag-amber { color: var(--amber); }
    @media (max-width: 980px) { .grid, .kpis, .cols { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">&#9888; {{ disclaimer }}</div>
    <div class="topbar">
      <div>
        <h1>RELIEFROUTE // OPS CONSOLE</h1>
        <div class="sub">Flood-Aware Supply Planner &bull; Radar Telemetry &amp; Route Replay</div>
      </div>
      <div class="sub" id="hudStatusTop">ACTIVE LEG: --</div>
    </div>
    {% if error %}<div class="error">{{ error }}</div>{% endif %}
    <div class="grid">
      <form class="panel" method="post">
        <strong>PARAMETERS</strong>
        <label>Truck Capacity (kg)</label><input type="number" name="capacity" value="{{ capacity }}" min="0" step="1" required />
        <label>Fuel Range (km)</label><input type="number" name="fuel_range" value="{{ fuel_range }}" min="0" step="1" required />
        <label>Hours-Waiting Weight (w_hours)</label><input type="number" name="w_hours" value="{{ w_hours }}" min="0" step="1" required />
        <label>Sort Algorithm</label>
        <select name="sort_algo">
          <option value="merge" {% if sort_algo == 'merge' %}selected{% endif %}>Merge Sort</option>
          <option value="quick_random" {% if sort_algo == 'quick_random' %}selected{% endif %}>Quick Sort (Random Pivot)</option>
        </select>
        <label>Knapsack Algorithm</label>
        <select name="knap_algo">
          <option value="dp" {% if knap_algo == 'dp' %}selected{% endif %}>DP 0/1 Knapsack</option>
          <option value="greedy" {% if knap_algo == 'greedy' %}selected{% endif %}>Greedy (Urgency/kg)</option>
        </select>
        <label>Dijkstra Variant</label>
        <select name="dijk_algo">
          <option value="heap" {% if dijk_algo == 'heap' %}selected{% endif %}>Binary Heap</option>
          <option value="linear" {% if dijk_algo == 'linear' %}selected{% endif %}>Linear Scan</option>
        </select>
        <label>Tour Ordering Method</label>
        <select name="tour_algo">
          <option value="held_karp" {% if tour_algo == 'held_karp' %}selected{% endif %}>Held-Karp (Exact, cap 12)</option>
          <option value="nearest_neighbor" {% if tour_algo == 'nearest_neighbor' %}selected{% endif %}>Nearest Neighbor</option>
          <option value="two_opt" {% if tour_algo == 'two_opt' %}selected{% endif %}>Nearest Neighbor + 2-Opt</option>
        </select>
        <label>Extra Blocked Roads (e.g. C1-C4, D0-C2)</label>
        <input type="text" name="extra_blocked" value="{{ extra_blocked }}" placeholder="C1-C4, C2-C5" />
        <button class="primary" type="submit">EXECUTE PIPELINE</button>
      </form>
      <div class="panel">
        <div class="kpis">
          <div class="kpi"><div class="k">TOTAL URGENCY</div><div class="v">{{ plan.load.total_urgency }}</div></div>
          <div class="kpi"><div class="k">WEIGHT LOADED</div><div class="v">{{ plan.load.total_weight }} kg</div></div>
          <div class="kpi"><div class="k">ROUTE DISTANCE</div><div class="v">{{ "%.2f"|format(plan.tour.total_distance) }} km</div></div>
          <div class="kpi"><div class="k">PIPELINE TIME</div><div class="v">{{ "%.2f"|format(pipeline_ms) }} ms</div></div>
        </div>
        <div class="map-box">
          <canvas id="mapCanvas" width="960" height="410"></canvas>
          <div id="hudCard" class="hud-card">
            <div id="hudStatus" class="hud-title">ACTIVE LEG: --</div>
            <div class="sub">URGENCY: <strong style="color:var(--green);">{{ plan.load.total_urgency }}</strong></div>
            <div class="sub">LOAD: <strong style="color:var(--text);">{{ plan.load.total_weight }} kg</strong></div>
            <div class="sub">DIST: <strong style="color:var(--green);">{{ "%.2f"|format(plan.tour.total_distance) }} km</strong></div>
          </div>
          <div id="tooltip" class="tooltip"></div>
        </div>
        <div class="legend">
          <span><i class="dot" style="background:#ffb020"></i>Depot (D0)</span>
          <span><i class="dot" style="background:#00f0ff"></i>Camp</span>
          <span><i class="dot" style="background:#ff3b5c"></i>Cut-off Camp / Blocked Road</span>
          <span><i class="dot" style="background:#00ff9d"></i>Convoy Route</span>
          <div class="btn-row" style="margin-top:0; margin-left:auto;">
            <button type="button" class="btn-mini" id="togglePlay">PAUSE</button>
            <button type="button" class="btn-mini" id="restartTour">REPLAY</button>
          </div>
        </div>
        <div class="sub" style="margin-top:8px;">
          Order: <strong>{{ " -> ".join(plan.tour.order) }}</strong>
          {% if plan.repaired %} | <span class="tag-amber">REPAIRED</span>{% endif %}
        </div>
        <table>
          <thead><tr><th>Method</th><th>Urgency</th><th>Weight</th><th>Route Dist (km)</th><th>Time (ms)</th></tr></thead>
          <tbody>
            {% for row in comparison %}
            <tr>
              <td>{{ row.method }}</td>
              <td>{{ row.urgency }}<div class="bar-wrap"><div class="bar-fill" style="width:{{ row.urgency_pct }}%"></div></div></td>
              <td>{{ row.weight }}</td><td>{{ row.distance }}</td><td>{{ row.time_ms }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
        <div class="cols">
          <div>
            <strong class="tag-red">CUT-OFF / REMOVED CAMPS</strong>
            <p class="sub">Cut-off: {{ cutoff_camps or "None" }} | Removed by repair: {{ plan.removed_camps or "None" }}</p>
            <strong>SELECTED REQUEST IDS</strong>
            <p class="sub">{{ plan.load.selected_ids or "None" }}</p>
          </div>
          <div>
            <strong class="tag-amber">URGENT REQUESTS LEFT BEHIND (TOP 8)</strong>
            <table>
              <thead><tr><th>ID</th><th>Camp</th><th>Item</th><th>Urgency</th></tr></thead>
              <tbody>
                {% for r in leftover_top %}
                <tr><td>{{ r.request_id }}</td><td>{{ r.camp_id }}</td><td>{{ r.item }}</td><td>{{ r.urgency }}</td></tr>
                {% endfor %}
              </tbody>
            </table>
          </div>
        </div>
        {% if rejected_rows %}
        <div style="margin-top:12px;"><strong class="tag-amber">REJECTED DATASET ROWS</strong><p class="sub">{{ rejected_rows | join("; ") }}</p></div>
        {% endif %}
      </div>
    </div>
  </div>
  <script>
    const nodes = {{ nodes_json | safe }}, edges = {{ edges_json | safe }}, order = {{ order_json | safe }};
    const canvas = document.getElementById("mapCanvas"), ctx = canvas.getContext("2d");
    const tooltip = document.getElementById("tooltip"), hudStatus = document.getElementById("hudStatus"), hudStatusTop = document.getElementById("hudStatusTop");
    const pad = 62, xs = nodes.map(n => n.x), ys = nodes.map(n => n.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const project = (x, y) => [pad + (x - minX) * ((canvas.width - pad * 2) / Math.max(1, maxX - minX)), canvas.height - (pad + (y - minY) * ((canvas.height - pad * 2) / Math.max(1, maxY - minY)))];
    const pos = {}; nodes.forEach(n => { pos[n.id] = project(n.x, n.y); });
    let progress = 0, sweepAngle = 0, playing = true;
    document.getElementById("togglePlay").addEventListener("click", e => { playing = !playing; e.target.textContent = playing ? "PAUSE" : "PLAY"; });
    document.getElementById("restartTour").addEventListener("click", () => { progress = 0; playing = true; document.getElementById("togglePlay").textContent = "PAUSE"; });
    canvas.addEventListener("mousemove", ev => {
      const rect = canvas.getBoundingClientRect();
      const mx = (ev.clientX - rect.left) * (canvas.width / rect.width), my = (ev.clientY - rect.top) * (canvas.height / rect.height);
      const hit = nodes.find(n => Math.hypot(mx - pos[n.id][0], my - pos[n.id][1]) <= 14);
      if (hit) {
        tooltip.style.display = "block"; tooltip.style.left = (ev.clientX - rect.left + 12) + "px"; tooltip.style.top = (ev.clientY - rect.top + 12) + "px";
        tooltip.innerHTML = `<strong>${hit.id}</strong> (${hit.x}, ${hit.y} km)<br>Status: ${hit.cutoff ? "CUT-OFF" : "REACHABLE"}`;
      } else tooltip.style.display = "none";
    });
    canvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
    const landPatches = Array.from({ length: 14 }, (_, i) => ({ cx: ((i * 173 + 90) % (canvas.width - 140)) + 70, cy: ((i * 97 + 60) % (canvas.height - 90)) + 45, rx: 55 + ((i * 31) % 75), ry: 32 + ((i * 19) % 48), rot: ((i * 0.65) % Math.PI) }));
    const waterBands = [[0, 310, 260, 255, 520, 365, 960, 330], [140, 0, 290, 145, 610, 95, 890, 0]];
    function drawBackdrop() {
      ctx.fillStyle = "#0b131e"; ctx.fillRect(0, 0, canvas.width, canvas.height);
      landPatches.forEach((p, idx) => { ctx.save(); ctx.translate(p.cx, p.cy); ctx.rotate(p.rot); ctx.beginPath(); ctx.ellipse(0, 0, p.rx, p.ry, 0, 0, Math.PI * 2); ctx.fillStyle = idx % 2 === 0 ? "rgba(31,47,66,0.55)" : "rgba(22,35,50,0.55)"; ctx.fill(); ctx.restore(); });
      ctx.save(); ctx.strokeStyle = "rgba(5,10,18,0.85)"; ctx.lineWidth = 18; ctx.lineCap = "round"; ctx.lineJoin = "round";
      waterBands.forEach(pts => { ctx.beginPath(); for (let i = 0; i < pts.length; i += 2) i === 0 ? ctx.moveTo(pts[i], pts[i + 1]) : ctx.lineTo(pts[i], pts[i + 1]); ctx.stroke(); }); ctx.restore();
      ctx.save(); ctx.strokeStyle = "rgba(130,165,195,0.11)"; ctx.lineWidth = 1.2;
      for (let i = 0; i < 9; i++) { ctx.beginPath(); ctx.moveTo(0, (i * 58) % canvas.height); ctx.quadraticCurveTo(canvas.width * 0.5, ((i * 91 + 120) % canvas.height), canvas.width, ((i * 73 + 40) % canvas.height)); ctx.stroke(); } ctx.restore();
    }
    function draw() {
      drawBackdrop();
      const depotPos = pos["D0"] || [canvas.width * 0.52, canvas.height * 0.56];
      [75, 150, 225, 300, 380].forEach(r => { ctx.beginPath(); ctx.arc(depotPos[0], depotPos[1], r, 0, Math.PI * 2); ctx.strokeStyle = "rgba(0,240,255,0.12)"; ctx.lineWidth = 1; ctx.stroke(); });
      const grad = ctx.createRadialGradient(depotPos[0], depotPos[1], 10, depotPos[0], depotPos[1], 430);
      grad.addColorStop(0, "rgba(0,255,157,0.14)"); grad.addColorStop(1, "rgba(0,240,255,0.0)");
      ctx.beginPath(); ctx.moveTo(depotPos[0], depotPos[1]); ctx.arc(depotPos[0], depotPos[1], 430, sweepAngle, sweepAngle + 0.24); ctx.closePath(); ctx.fillStyle = grad; ctx.fill();
      edges.forEach(e => {
        const p1 = pos[e.from], p2 = pos[e.to]; if (!p1 || !p2) return;
        ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
        ctx.strokeStyle = e.status === "open" ? "rgba(140,215,235,0.22)" : "rgba(255,59,92,0.85)";
        ctx.setLineDash(e.status === "open" ? [] : [8, 6]); ctx.lineWidth = e.status === "open" ? 1.6 : 2.6; ctx.stroke();
      });
      ctx.setLineDash([]);
      const legs = Math.max(0, order.length - 1);
      if (legs > 0) {
        const clamped = Math.min(progress, legs), fullLegs = Math.floor(clamped), frac = clamped - fullLegs;
        for (let i = 0; i < fullLegs; i++) { const a = pos[order[i]], b = pos[order[i + 1]]; if (!a || !b) continue; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = "#00ff9d"; ctx.lineWidth = 4; ctx.shadowColor = "#00ff9d"; ctx.shadowBlur = 14; ctx.stroke(); ctx.shadowBlur = 0; }
        const idx = Math.min(fullLegs, legs - 1), a = pos[order[idx]], b = pos[order[idx + 1]];
        if (a && b) {
          const tx = a[0] + (b[0] - a[0]) * frac, ty = a[1] + (b[1] - a[1]) * frac;
          ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(tx, ty); ctx.strokeStyle = "#00ff9d"; ctx.lineWidth = 4; ctx.shadowColor = "#00ff9d"; ctx.shadowBlur = 14; ctx.stroke(); ctx.shadowBlur = 0;
          ctx.beginPath(); ctx.arc(tx, ty, 14, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,255,157,0.22)"; ctx.fill();
          ctx.beginPath(); ctx.arc(tx, ty, 6.5, 0, Math.PI * 2); ctx.fillStyle = "#00ff9d"; ctx.fill();
          const legLabel = `ACTIVE LEG: ${order[idx]} -> ${order[idx + 1]}`;
          hudStatus.textContent = legLabel; hudStatusTop.textContent = legLabel;
        }
      }
      nodes.forEach(n => {
        const [x, y] = pos[n.id], isDepot = n.id === "D0", color = isDepot ? "#ffb020" : (n.cutoff ? "#ff3b5c" : "#00f0ff"), radius = isDepot ? 9 : 6;
        ctx.beginPath(); ctx.arc(x, y, radius + 6, 0, Math.PI * 2); ctx.fillStyle = isDepot ? "rgba(255,176,32,0.22)" : (n.cutoff ? "rgba(255,59,92,0.22)" : "rgba(0,240,255,0.20)"); ctx.fill();
        ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
        ctx.fillStyle = "#eef7ff"; ctx.font = "600 12px JetBrains Mono"; ctx.fillText(n.id, x + 11, y - 6);
      });
      if (playing) { sweepAngle = (sweepAngle + 0.015) % (Math.PI * 2); if (legs > 0) progress = (progress + 0.012) % (legs + 0.6); }
      requestAnimationFrame(draw);
    }
    draw();
  </script>
</body>
</html>
"""


def _parse_blocked(raw: str) -> Set[Tuple[str, str]]:
    blocked: Set[Tuple[str, str]] = set()
    for part in (raw or "").split(","):
        token = part.strip().upper()
        if not token:
            continue
        if "-" not in token:
            raise ValueError(f"Invalid blocked road '{token}'. Use format like C1-C4.")
        u, v = [x.strip() for x in token.split("-", 1)]
        blocked.add((u, v))
        blocked.add((v, u))
    return blocked


def _load_experiment_rows() -> List[Dict[str, str]]:
    exp_path = ROOT / "experiments" / "results" / "knapsack_benchmark.csv"
    if not exp_path.exists():
        return []
    with exp_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.route("/", methods=["GET", "POST"])
def index():
    error, capacity, fuel_range, w_hours = None, 1000, 350.0, 5
    sort_algo, knap_algo, dijk_algo, tour_algo, extra_blocked_raw = "quick_random", "dp", "heap", "held_karp", "C1-C4"
    bundle = load_dataset(ROOT / "Data")
    if request.method == "POST":
        try:
            capacity = int(request.form.get("capacity", "1000"))
            fuel_range = float(request.form.get("fuel_range", "350"))
            w_hours = int(request.form.get("w_hours", "5"))
            if capacity < 0 or fuel_range < 0 or w_hours < 0:
                raise ValueError("Capacity, fuel range, and w_hours must be non-negative.")
            sort_algo = request.form.get("sort_algo", "quick_random")
            knap_algo = request.form.get("knap_algo", "dp")
            dijk_algo = request.form.get("dijk_algo", "heap")
            tour_algo = request.form.get("tour_algo", "held_karp")
            extra_blocked_raw = request.form.get("extra_blocked", "")
            blocked_pairs = _parse_blocked(extra_blocked_raw)
        except Exception as exc:
            error = str(exc)
            blocked_pairs = set()
    else:
        blocked_pairs = _parse_blocked(extra_blocked_raw)

    t0 = time.perf_counter()
    key_fn = lambda r: default_request_key(r, w_hours=w_hours)
    ranked = quick_sort(bundle.requests, key=key_fn, pivot_mode="random") if sort_algo == "quick_random" else merge_sort(bundle.requests, key=key_fn)
    sp = (dijkstra_linear if dijk_algo == "linear" else dijkstra_heap)(bundle.adj, "D0", extra_blocked=blocked_pairs)
    cutoff_camps = [c for c in sp.unreachable if c != "D0"]
    reachable_requests = [r for r in ranked if r.camp_id not in set(cutoff_camps)]
    initial_load = (knapsack_greedy if knap_algo == "greedy" else knapsack_dp)(reachable_requests, capacity, w_hours=w_hours)
    plan = plan_and_repair(reachable_requests, initial_load, bundle.adj, capacity, fuel_range, method=tour_algo, w_hours=w_hours, held_karp_limit=12, depot="D0")
    pipeline_ms = (time.perf_counter() - t0) * 1000.0

    dp_load = knapsack_dp(reachable_requests, capacity, w_hours=w_hours)
    gr_load = knapsack_greedy(reachable_requests, capacity, w_hours=w_hours)
    camps_for_cmp = sorted({r.camp_id for r in reachable_requests if r.request_id in set(dp_load.selected_ids)})
    hk_tour = tsp_held_karp(camps_for_cmp, bundle.adj, depot="D0", max_stops=12) if len(camps_for_cmp) <= 12 else None
    nn_tour = tsp_nearest_neighbor(camps_for_cmp, bundle.adj, depot="D0")
    raw_rows = [
        ("DP + Held-Karp", dp_load.total_urgency, dp_load.total_weight, "cap>12" if hk_tour is None else f"{hk_tour.total_distance:.2f}", "-"),
        ("Greedy + Nearest Neighbor", gr_load.total_urgency, gr_load.total_weight, f"{nn_tour.total_distance:.2f}", "-"),
        (f"Active ({plan.load.method} + {plan.tour.method})", plan.load.total_urgency, plan.load.total_weight, "inf" if math.isinf(plan.tour.total_distance) else f"{plan.tour.total_distance:.2f}", f"{pipeline_ms:.2f}"),
    ]
    max_u = max([r[1] for r in raw_rows] + [1])
    comparison = [{"method": m, "urgency": u, "urgency_pct": round((u / max_u) * 100.0, 1), "weight": w, "distance": d, "time_ms": t} for m, u, w, d, t in raw_rows]
    selected_set = set(plan.load.selected_ids)
    leftover = [{"request_id": r.request_id, "camp_id": r.camp_id, "item": r.item, "urgency": compute_urgency(r, w_hours)} for r in ranked if r.request_id not in selected_set][:8]
    nodes_json = [{"id": loc.location_id, "x": loc.x_km, "y": loc.y_km, "cutoff": loc.location_id in set(cutoff_camps)} for loc in bundle.locations.values()]
    edges_json, seen_edges = [], set()
    for u, edges in bundle.adj.items():
        for e in edges:
            key = tuple(sorted((u, e.to_id)))
            if key in seen_edges:
                continue
            seen_edges.add(key)
            edges_json.append({"from": u, "to": e.to_id, "status": "blocked" if ((u, e.to_id) in blocked_pairs or e.status != "open") else "open"})

    return render_template_string(
        HTML_TEMPLATE, disclaimer=DISCLAIMER, error=error, capacity=capacity, fuel_range=fuel_range, w_hours=w_hours,
        sort_algo=sort_algo, knap_algo=knap_algo, dijk_algo=dijk_algo, tour_algo=tour_algo, extra_blocked=extra_blocked_raw,
        plan=plan, pipeline_ms=pipeline_ms, comparison=comparison, cutoff_camps=cutoff_camps, leftover_top=leftover,
        rejected_rows=bundle.rejected_rows, nodes_json=json.dumps(nodes_json), edges_json=json.dumps(edges_json), order_json=json.dumps(plan.tour.order),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)