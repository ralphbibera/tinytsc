"""Procedural synthetic CityFlow roadnet & flow generator for zero-shot TSC."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# CityFlow standard grid directions: 0=East(+x), 1=North(+y), 2=West(-x), 3=South(-y)
DIR_DELTA = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}


@dataclass
class ScenarioSpec:
    name: str
    seed: int
    rows: int
    cols: int
    block_regime: str  # "short_grid", "mixed_urban", "long_arterial"
    ew_block_range: tuple[float, float]
    ns_block_range: tuple[float, float]
    lanes_ew: int  # 3 ([L, T, R]) or 4 ([L, T, T, R])
    lanes_ns: int  # 3 or 4
    speed_ew: float  # m/s
    speed_ns: float  # m/s
    demand_regime: str  # "light", "moderate", "heavy", "gridlock_stress"
    base_rate_per_portal: float  # vehicles / sec / entry portal
    n_surges: int
    surge_amp: float  # peak multiplier added on top of base rate
    ew_share: float  # fraction of entries starting on EW portals
    tidal_bias: float  # [-0.45, +0.45] directional imbalance (flips on wave 2)
    p_left: float
    p_right: float
    hotspot_prob: float  # fraction of surge trips focused on 1-2 busy corridors
    sim_seconds: int = 3600
    topology: str = "grid"  # "grid" (4-arm) or "t" (mixed 3-arm T-junctions)
    n_green_phases: int = 4  # 4 (standard) or 8 (NEMA 4 standard + 4 split-approach)


def sample_random_spec(seed: int, name: str | None = None) -> ScenarioSpec:
    """Sample a diverse random scenario covering 3x3-6x6 grids and 150m-900m blocks."""
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(3, 7))
    cols = int(rng.integers(3, 7))

    block_regime = str(
        rng.choice(["short_grid", "mixed_urban", "long_arterial"], p=[0.35, 0.40, 0.25])
    )
    if block_regime == "short_grid":
        ew_lo, ew_hi = 150.0, float(rng.uniform(220.0, 340.0))
        ns_lo, ns_hi = 150.0, float(rng.uniform(220.0, 340.0))
    elif block_regime == "mixed_urban":
        ew_lo = float(rng.uniform(150.0, 320.0))
        ew_hi = float(rng.uniform(max(ew_lo + 80.0, 400.0), 900.0))
        ns_lo = float(rng.uniform(150.0, 320.0))
        ns_hi = float(rng.uniform(max(ns_lo + 80.0, 400.0), 900.0))
    else:
        ew_lo, ew_hi = float(rng.uniform(420.0, 600.0)), float(rng.uniform(680.0, 900.0))
        ns_lo, ns_hi = float(rng.uniform(420.0, 600.0)), float(rng.uniform(680.0, 900.0))

    lanes_ew = int(rng.choice([3, 4], p=[0.7, 0.3]))
    lanes_ns = int(rng.choice([3, 4], p=[0.7, 0.3]))
    speed_ew = float(np.round(rng.uniform(10.0, 14.5), 2))
    speed_ns = float(np.round(rng.uniform(10.0, 14.5), 2))

    demand_regime = str(
        rng.choice(["light", "moderate", "heavy", "gridlock_stress"], p=[0.15, 0.35, 0.30, 0.20])
    )
    # Scale per-portal arrival rate gently down on larger grids (longer average trip hops)
    grid_scale = math.sqrt(16.0 / (rows * cols))
    base_ranges = {
        "light": (0.045, 0.085),
        "moderate": (0.085, 0.145),
        "heavy": (0.140, 0.215),
        "gridlock_stress": (0.195, 0.285),
    }
    lo, hi = base_ranges[demand_regime]
    base_rate = float(rng.uniform(lo, hi) * grid_scale)
    n_surges = int(rng.integers(1, 4))
    surge_amp = float(rng.uniform(1.0, 3.2))

    ew_share = float(rng.uniform(0.32, 0.68))
    tidal_bias = float(rng.uniform(-0.38, 0.38))

    # Turning-ratio randomization (always keeps p_straight >= 0.35)
    p_left = float(rng.uniform(0.08, 0.36))
    p_right = float(rng.uniform(0.06, 0.24))
    if p_left + p_right > 0.62:
        scale = 0.62 / (p_left + p_right)
        p_left *= scale
        p_right *= scale

    hotspot_prob = float(rng.uniform(0.10, 0.55))
    topology = "t" if rng.random() < 0.35 else "grid"
    return ScenarioSpec(
        name=name or f"syn_{rows}x{cols}_s{seed}",
        seed=seed,
        rows=rows,
        cols=cols,
        block_regime=block_regime,
        ew_block_range=(round(ew_lo, 1), round(ew_hi, 1)),
        ns_block_range=(round(ns_lo, 1), round(ns_hi, 1)),
        lanes_ew=lanes_ew,
        lanes_ns=lanes_ns,
        speed_ew=speed_ew,
        speed_ns=speed_ns,
        demand_regime=demand_regime,
        base_rate_per_portal=round(base_rate, 4),
        n_surges=n_surges,
        surge_amp=round(surge_amp, 2),
        ew_share=round(ew_share, 3),
        tidal_bias=round(tidal_bias, 3),
        p_left=round(p_left, 3),
        p_right=round(p_right, 3),
        hotspot_prob=round(hotspot_prob, 3),
        topology=topology,
    )


def _lane_roles(n_lanes: int) -> dict[str, list[int]]:
    """Dedicated lane indices (0=inner/left, last=outer/right); supports 1-4 lane corridors."""
    if n_lanes == 1:
        return {"turn_left": [0], "go_straight": [0], "turn_right": [0]}
    if n_lanes == 2:
        return {"turn_left": [0], "go_straight": [0, 1], "turn_right": [1]}
    if n_lanes == 3:
        return {"turn_left": [0], "go_straight": [1], "turn_right": [2]}
    if n_lanes == 4:
        return {"turn_left": [0], "go_straight": [1, 2], "turn_right": [3]}
    raise ValueError(f"Unsupported n_lanes={n_lanes}; expected 1-4")


def _sample_t_removals(spec: ScenarioSpec, R: int, C: int) -> set:
    """Choose road arms to delete so that signalized nodes become 3-arm T-junctions.

    Every real node keeps degree >= 3 and the real-node graph stays connected.
    """
    rng = np.random.default_rng(spec.seed + 303)
    nodes = [(c, r) for c in range(1, C + 1) for r in range(1, R + 1)]
    node_set = set(nodes)
    edges = set()
    for c, r in nodes:
        for _d, (dc, dr) in DIR_DELTA.items():
            tgt = (c + dc, r + dr)
            if tgt in node_set or (
                0 <= tgt[0] <= C + 1
                and 0 <= tgt[1] <= R + 1
                and (tgt[0] in (0, C + 1)) != (tgt[1] in (0, R + 1))
            ):
                edges.add(frozenset({(c, r), tgt}))

    kept = set(edges)
    cand = list(edges)
    rng.shuffle(cand)
    n_target = int(float(rng.uniform(0.18, 0.32)) * len(cand))
    removed = set()
    for e in cand:
        if len(removed) >= n_target:
            break
        a, b = tuple(e)
        touching = [n for n in (a, b) if n in node_set]
        if any((sum(1 for x in kept if n in x) - 1) < 3 for n in touching):
            continue
        kept.discard(e)
        adj = {n: [] for n in nodes}
        for x in kept:
            u, v = tuple(x)
            if u in node_set and v in node_set:
                adj[u].append(v)
                adj[v].append(u)
        seen = {nodes[0]}
        stack = [nodes[0]]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) != len(nodes):
            kept.add(e)
            continue
        removed.add(e)
    return removed


def build_roadnet(spec: ScenarioSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a valid CityFlow roadnet JSON and routing graph metadata."""
    rng = np.random.default_rng(spec.seed + 101)
    R, C = spec.rows, spec.cols

    # Sample column (EW) and row (NS) block lengths in [150m, 900m]
    dx = rng.uniform(spec.ew_block_range[0], spec.ew_block_range[1], size=C + 1)
    dy = rng.uniform(spec.ns_block_range[0], spec.ns_block_range[1], size=R + 1)
    dx = np.clip(np.round(dx, 1), 150.0, 900.0)
    dy = np.clip(np.round(dy, 1), 150.0, 900.0)

    xs = np.concatenate([[0.0], np.cumsum(dx)])
    ys = np.concatenate([[0.0], np.cumsum(dy)])

    inter_width = float(max(spec.lanes_ew, spec.lanes_ns) * 4.0 + 3.0)
    removed_edges: set = _sample_t_removals(spec, R, C) if spec.topology == "t" else set()

    def inter_id(c: int, r: int) -> str:
        return f"intersection_{c}_{r}"

    def road_id(c: int, r: int, d: int) -> str:
        return f"road_{c}_{r}_{d}"

    def is_real(c: int, r: int) -> bool:
        return 1 <= c <= C and 1 <= r <= R

    def is_virtual(c: int, r: int) -> bool:
        return ((c in (0, C + 1)) and (1 <= r <= R)) or ((r in (0, R + 1)) and (1 <= c <= C))

    # 1. Build roads between every adjacent (real <-> real) and (virtual <-> real) node pair
    roads: list[dict[str, Any]] = []
    road_meta: dict[str, dict[str, Any]] = {}
    inter_roads: dict[tuple[int, int], list[str]] = {}

    for c in range(C + 2):
        for r in range(R + 2):
            if not (is_real(c, r) or is_virtual(c, r)):
                continue
            inter_roads.setdefault((c, r), [])
            for d, (dc, dr) in DIR_DELTA.items():
                nc, nr = c + dc, r + dr
                if not (is_real(nc, nr) or is_virtual(nc, nr)):
                    continue
                if is_virtual(c, r) and is_virtual(nc, nr):
                    continue
                if frozenset({(c, r), (nc, nr)}) in removed_edges:
                    continue
                rid = road_id(c, r, d)
                is_ew = d in (0, 2)
                n_lanes = spec.lanes_ew if is_ew else spec.lanes_ns
                max_spd = spec.speed_ew if is_ew else spec.speed_ns
                roads.append(
                    {
                        "id": rid,
                        "points": [
                            {"x": float(xs[c]), "y": float(ys[r])},
                            {"x": float(xs[nc]), "y": float(ys[nr])},
                        ],
                        "lanes": [
                            {"width": 4.0, "maxSpeed": float(max_spd)} for _ in range(n_lanes)
                        ],
                        "startIntersection": inter_id(c, r),
                        "endIntersection": inter_id(nc, nr),
                    }
                )
                road_meta[rid] = {
                    "start": (c, r),
                    "end": (nc, nr),
                    "dir": d,
                    "n_lanes": n_lanes,
                    "length": float(math.hypot(xs[nc] - xs[c], ys[nr] - ys[r])),
                }
                inter_roads.setdefault((c, r), []).append(rid)
                inter_roads.setdefault((nc, nr), []).append(rid)

    # 2. Build intersections, roadLinks, laneLinks, and 5-phase trafficLight schedules
    intersections: list[dict[str, Any]] = []
    transitions: dict[str, dict[str, str]] = {}  # road_id -> {turn_type: next_road_id}

    for c in range(C + 2):
        for r in range(R + 2):
            if not (is_real(c, r) or is_virtual(c, r)):
                continue
            iid = inter_id(c, r)
            if is_virtual(c, r) and not inter_roads.get((c, r)):
                continue
            if is_virtual(c, r):
                intersections.append(
                    {
                        "id": iid,
                        "point": {"x": float(xs[c]), "y": float(ys[r])},
                        "width": 0.0,
                        "roads": sorted(set(inter_roads[(c, r)])),
                        "roadLinks": [],
                        "trafficLight": {"roadLinkIndices": [], "lightphases": []},
                        "virtual": True,
                    }
                )
                continue

            road_links: list[dict[str, Any]] = []
            right_idxs: list[int] = []
            ew_straight: list[int] = []
            ns_straight: list[int] = []
            ew_left: list[int] = []
            ns_left: list[int] = []
            dir_links: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}

            for in_dir in (0, 1, 2, 3):
                dc, dr = DIR_DELTA[in_dir]
                src_road = road_id(c - dc, r - dr, in_dir)
                if src_road not in road_meta:
                    continue
                in_lanes = road_meta[src_road]["n_lanes"]
                roles = _lane_roles(in_lanes)
                transitions.setdefault(src_road, {})

                moves = [
                    ("go_straight", in_dir),
                    ("turn_left", (in_dir + 1) % 4),
                    ("turn_right", (in_dir - 1) % 4),
                ]
                for m_type, out_dir in moves:
                    dst_road = road_id(c, r, out_dir)
                    if dst_road not in road_meta:
                        continue
                    out_lanes = road_meta[dst_road]["n_lanes"]
                    lane_links = [
                        {"startLaneIndex": sl, "endLaneIndex": el, "points": []}
                        for sl in roles[m_type]
                        for el in range(out_lanes)
                    ]
                    rl_idx = len(road_links)
                    road_links.append(
                        {
                            "type": m_type,
                            "startRoad": src_road,
                            "endRoad": dst_road,
                            "direction": in_dir,
                            "laneLinks": lane_links,
                        }
                    )
                    transitions[src_road][m_type] = dst_road

                    if m_type == "turn_right":
                        right_idxs.append(rl_idx)
                    elif m_type == "go_straight":
                        (ew_straight if in_dir in (0, 2) else ns_straight).append(rl_idx)
                        dir_links[in_dir].append(rl_idx)
                    else:
                        (ew_left if in_dir in (0, 2) else ns_left).append(rl_idx)
                        dir_links[in_dir].append(rl_idx)

            lightphases = [
                {"time": 5, "availableRoadLinks": list(right_idxs)},
                {"time": 30, "availableRoadLinks": ew_straight + right_idxs},
                {"time": 30, "availableRoadLinks": ns_straight + right_idxs},
                {"time": 30, "availableRoadLinks": ew_left + right_idxs},
                {"time": 30, "availableRoadLinks": ns_left + right_idxs},
            ]
            if spec.n_green_phases >= 8:
                for d_idx in (0, 2, 1, 3):
                    if dir_links[d_idx]:
                        lightphases.append(
                            {"time": 30, "availableRoadLinks": dir_links[d_idx] + right_idxs}
                        )
            intersections.append(
                {
                    "id": iid,
                    "point": {"x": float(xs[c]), "y": float(ys[r])},
                    "width": inter_width,
                    "roads": sorted(set(inter_roads[(c, r)])),
                    "roadLinks": road_links,
                    "trafficLight": {
                        "roadLinkIndices": list(range(len(road_links))),
                        "lightphases": lightphases,
                    },
                    "virtual": False,
                }
            )

    # Entry portals: virtual -> real; exit roads: real -> virtual
    entry_portals: list[dict[str, Any]] = []
    for rid, m in road_meta.items():
        sc, sr = m["start"]
        ec, er = m["end"]
        if is_virtual(sc, sr) and is_real(ec, er):
            entry_portals.append(
                {
                    "road": rid,
                    "dir": m["dir"],
                    "axis": "ew" if m["dir"] in (0, 2) else "ns",
                    "corridor": sr if m["dir"] in (0, 2) else sc,
                }
            )

    roadnet = {"intersections": intersections, "roads": roads}
    meta = {
        "dx": dx.tolist(),
        "dy": dy.tolist(),
        "road_meta": road_meta,
        "transitions": transitions,
        "entry_portals": entry_portals,
        "is_real": lambda c, r: is_real(c, r),
        "topology": spec.topology,
    }
    return roadnet, meta


def _sample_acyclic_route(
    start_road: str,
    meta: dict[str, Any],
    rng: np.random.Generator,
    p_left: float,
    p_right: float,
    max_hops: int,
) -> tuple[list[str], dict[str, int]]:
    """Sample a valid, loop-free boundary-to-boundary route with randomized turns."""
    p_straight = max(0.05, 1.0 - p_left - p_right)
    base_probs = {"go_straight": p_straight, "turn_left": p_left, "turn_right": p_right}
    road_meta = meta["road_meta"]
    transitions = meta["transitions"]
    is_real_fn = meta["is_real"]

    route = [start_road]
    visited = {road_meta[start_road]["start"], road_meta[start_road]["end"]}
    turn_counts = {"turn_left": 0, "go_straight": 0, "turn_right": 0}
    cur = start_road

    for _ in range(max_hops):
        end_node = road_meta[cur]["end"]
        if not is_real_fn(*end_node):
            break
        opts = transitions[cur]

        # Filter to moves that do not revisit an already-visited intersection
        valid = [(mt, nr) for mt, nr in opts.items() if road_meta[nr]["end"] not in visited]
        if not valid:
            # Prefer immediate exit if available; otherwise stop cleanly
            exits = [(mt, nr) for mt, nr in opts.items() if not is_real_fn(*road_meta[nr]["end"])]
            valid = exits if exits else list(opts.items())

        # Gently prefer finishing if route is already long
        weights = np.array([base_probs[mt] for mt, _ in valid], dtype=np.float64)
        if len(route) >= max_hops - 2:
            for idx, (_, nr) in enumerate(valid):
                if not is_real_fn(*road_meta[nr]["end"]):
                    weights[idx] *= 5.0
        weights /= weights.sum()

        pick = int(rng.choice(len(valid), p=weights))
        mt, nxt = valid[pick]
        route.append(nxt)
        turn_counts[mt] += 1
        visited.add(road_meta[nxt]["end"])
        cur = nxt

    return route, turn_counts


def build_flows(
    spec: ScenarioSpec, meta: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate 1-hour CityFlow vehicle arrivals with rush-hour surges and turning diversity."""
    rng = np.random.default_rng(spec.seed + 202)
    T = spec.sim_seconds
    portals = meta["entry_portals"]
    n_portals = len(portals)

    # Surge waves: Gaussian peaks with optional tidal direction flip across waves
    wave_centers = np.sort(rng.uniform(420.0, T - 650.0, size=spec.n_surges))
    wave_sigmas = rng.uniform(180.0, 520.0, size=spec.n_surges)
    wave_amps = rng.uniform(0.65, 1.25, size=spec.n_surges) * spec.surge_amp
    wave_tidal = [
        spec.tidal_bias if (w % 2 == 0) else -spec.tidal_bias for w in range(spec.n_surges)
    ]

    # Pick 1-2 hotspot corridors per scenario (mimics major arterials / stadium exits)
    hot_row = int(rng.integers(1, spec.rows + 1))
    hot_col = int(rng.integers(1, spec.cols + 1))

    # Compute per-portal time-varying rate in 10s buckets (fast inhomogeneous Poisson)
    dt = 10
    n_bins = (T - 20) // dt
    veh_template = {
        "length": 5.0,
        "width": 2.0,
        "maxPosAcc": 2.0,
        "maxNegAcc": 4.5,
        "usualPosAcc": 2.0,
        "usualNegAcc": 4.5,
        "minGap": 2.5,
        "maxSpeed": 16.67,
        "headwayTime": 1.5,
    }

    # Portal baseline weights (EW vs NS share + gentle per-portal heterogeneity)
    ew_portals = [p for p in portals if p["axis"] == "ew"]
    ns_portals = [p for p in portals if p["axis"] == "ns"]
    portal_jitter = rng.uniform(0.75, 1.25, size=n_portals)

    base_weights = np.zeros(n_portals, dtype=np.float64)
    for i, p in enumerate(portals):
        axis_share = (
            (spec.ew_share / max(1, len(ew_portals)))
            if p["axis"] == "ew"
            else ((1.0 - spec.ew_share) / max(1, len(ns_portals)))
        )
        base_weights[i] = axis_share * n_portals * portal_jitter[i]
    base_weights /= np.mean(base_weights)

    flows: list[dict[str, Any]] = []
    turn_totals = {"turn_left": 0, "go_straight": 0, "turn_right": 0}
    bins_5m = np.zeros(12, dtype=np.int64)
    max_hops = spec.rows + spec.cols + 4

    for b in range(n_bins):
        t0 = b * dt
        t_mid = t0 + 0.5 * dt

        # Evaluate active surge waves at t_mid
        surge_mult = np.ones(n_portals, dtype=np.float64)
        for w in range(spec.n_surges):
            g = math.exp(-0.5 * ((t_mid - wave_centers[w]) / wave_sigmas[w]) ** 2)
            if g < 0.02:
                continue
            tb = wave_tidal[w]
            for i, p in enumerate(portals):
                dir_factor = (1.0 + tb) if p["dir"] in (0, 1) else (1.0 - tb)
                is_hot = (p["axis"] == "ew" and p["corridor"] == hot_row) or (
                    p["axis"] == "ns" and p["corridor"] == hot_col
                )
                hot_boost = (
                    (1.0 + 1.8 * spec.hotspot_prob) if is_hot else (1.0 - 0.35 * spec.hotspot_prob)
                )
                surge_mult[i] += wave_amps[w] * g * max(0.2, dir_factor) * max(0.3, hot_boost)

        # Sample Poisson arrivals per portal in this 10s bin
        lam = spec.base_rate_per_portal * base_weights * surge_mult * dt
        counts = rng.poisson(lam)
        for i, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            arr_times = rng.integers(t0, t0 + dt, size=int(cnt))
            # Slightly jitter turning ratios on surge waves vs ambient flow
            p_l = float(np.clip(spec.p_left + rng.normal(0.0, 0.02), 0.04, 0.45))
            p_r = float(np.clip(spec.p_right + rng.normal(0.0, 0.02), 0.04, 0.30))
            for st in arr_times:
                route, tc = _sample_acyclic_route(portals[i]["road"], meta, rng, p_l, p_r, max_hops)
                if len(route) < 2:
                    continue
                st_int = int(st)
                flows.append(
                    {
                        "vehicle": veh_template,
                        "route": route,
                        "interval": 1.0,
                        "startTime": st_int,
                        "endTime": st_int,
                    }
                )
                bins_5m[min(11, st_int // 300)] += 1
                for k in turn_totals:
                    turn_totals[k] += tc[k]

    flows.sort(key=lambda x: x["startTime"])
    tot_turns = max(1, sum(turn_totals.values()))
    stats = {
        "n_vehicles": len(flows),
        "avg_hops": float(np.mean([len(f["route"]) for f in flows])) if flows else 0.0,
        "peak_5m": int(bins_5m.max()),
        "mean_5m": float(bins_5m.mean()),
        "surge_ratio": float(bins_5m.max() / max(1.0, bins_5m.mean())),
        "turn_pct": {k: round(100.0 * v / tot_turns, 1) for k, v in turn_totals.items()},
        "block_min_m": float(min(min(meta["dx"]), min(meta["dy"]))),
        "block_med_m": float(np.median(meta["dx"] + meta["dy"])),
        "block_max_m": float(max(max(meta["dx"]), max(meta["dy"]))),
    }
    return flows, stats


def generate_scenario(spec: ScenarioSpec, out_dir: Path) -> dict[str, Any]:
    """Write roadnet.json, flow.json, and meta.json for a scenario."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roadnet, meta = build_roadnet(spec)
    flows, stats = build_flows(spec, meta)

    rn_file = f"roadnet_{spec.name}.json"
    fl_file = f"flow_{spec.name}.json"
    (out_dir / rn_file).write_text(json.dumps(roadnet), encoding="utf-8")
    (out_dir / fl_file).write_text(json.dumps(flows), encoding="utf-8")

    summary = {
        "spec": asdict(spec),
        "stats": stats,
        "roadnet": rn_file,
        "flow": fl_file,
        "dir": str(out_dir.resolve()),
    }
    (out_dir / f"meta_{spec.name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_roadnet(
    roadnet_path: str, veh_slot_m: float = 7.5
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Phase-agnostic CityFlow parser returning lane mappings, drivable lengths, and 1-hop neighbors."""
    with open(roadnet_path, encoding="utf-8") as f:
        rn = json.load(f)

    inter_width = {i["id"]: float(i.get("width", 0.0)) for i in rn.get("intersections", [])}
    inter_virtual = {i["id"]: bool(i.get("virtual", False)) for i in rn.get("intersections", [])}

    road_len: dict[str, float] = {}
    drivable_len: dict[str, float] = {}
    road_endpoints: dict[str, tuple[str, str]] = {}
    for r in rn.get("roads", []):
        pts = r.get("points", [])
        seg_len = sum(
            math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(pts[:-1], pts[1:])
        )
        seg_len = max(seg_len, 1.0)
        si, ei = r.get("startIntersection", ""), r.get("endIntersection", "")
        road_len[r["id"]] = seg_len
        drivable_len[r["id"]] = max(
            20.0, seg_len - inter_width.get(si, 0.0) - inter_width.get(ei, 0.0)
        )
        road_endpoints[r["id"]] = (si, ei)

    intersections: dict[str, dict[str, Any]] = {}
    for inter in rn["intersections"]:
        if inter.get("virtual", False):
            continue
        iid = inter["id"]
        rlinks = inter.get("roadLinks", [])
        phases = inter.get("trafficLight", {}).get("lightphases", [])
        if not phases:
            continue

        yellow_idx: int | None = None
        greens: list[int] = []
        lanes: dict[int, tuple[tuple[str, ...], tuple[str, ...], float, float]] = {}
        all_in = set()
        neighbors = set()

        for p_idx, ph in enumerate(phases):
            in_l, out_l = set(), set()
            non_right = 0
            for rl_idx in ph["availableRoadLinks"]:
                rl = rlinks[rl_idx]
                if rl.get("type") == "turn_right":
                    continue
                non_right += 1
                s_rd, e_rd = rl["startRoad"], rl["endRoad"]
                si, _ = road_endpoints.get(s_rd, ("", ""))
                _, ei = road_endpoints.get(e_rd, ("", ""))
                if si and not inter_virtual.get(si, True) and si != iid:
                    neighbors.add(si)
                if ei and not inter_virtual.get(ei, True) and ei != iid:
                    neighbors.add(ei)
                for ll in rl["laneLinks"]:
                    in_l.add(f"{s_rd}_{ll['startLaneIndex']}")
                    out_l.add(f"{e_rd}_{ll['endLaneIndex']}")
            if non_right == 0:
                if yellow_idx is None:
                    yellow_idx = p_idx
            else:
                greens.append(p_idx)
                in_t = tuple(sorted(in_l))
                out_t = tuple(sorted(out_l))
                scale = len(in_t) / max(1, len(out_t))
                out_cap = sum(
                    max(1.0, drivable_len.get(l.rsplit("_", 1)[0], 300.0) / veh_slot_m)
                    for l in out_t
                )
                lanes[p_idx] = (in_t, out_t, out_cap, scale)
                all_in.update(in_t)

        if yellow_idx is None or not greens:
            raise ValueError(
                f"Intersection {iid}: invalid phases (yellow={yellow_idx}, greens={len(greens)})"
            )
        intersections[iid] = {
            "yellow": yellow_idx,
            "greens": tuple(greens),
            "lanes": lanes,
            "all_in": tuple(sorted(all_in)),
            "neighbors": tuple(sorted(neighbors)),
        }

    return intersections, road_len


def build_curriculum_specs():
    """Build the 16-train / 6-val synthetic curriculum described in the plan."""
    from dataclasses import replace

    train_grids = [(3, 3)] * 6 + [(4, 4)] * 6 + [(3, 5), (5, 3), (3, 5), (5, 3)]
    val_grids = [(4, 4), (4, 4), (5, 3), (5, 3), (5, 5), (6, 4)]
    demand_tiers = [
        ("light", 0.35),
        ("moderate", 0.50),
        ("heavy", 0.70),
        ("gridlock_stress", 0.95),
    ]

    def _world(seed, name, rows, cols, tier_idx, idx):
        sp = sample_random_spec(seed, name=name)
        regime, scale = demand_tiers[tier_idx % len(demand_tiers)]
        # alternate asymmetric corridors on half the worlds
        lanes_ew = 4 if idx % 2 == 0 else 3
        lanes_ns = 1 if idx % 4 == 0 else (2 if idx % 4 == 1 else 3)
        block_low = 200.0 if idx % 3 == 0 else (350.0 if idx % 3 == 1 else 600.0)
        block_high = 350.0 if idx % 3 == 0 else (600.0 if idx % 3 == 1 else 850.0)
        sp = replace(
            sp,
            rows=rows,
            cols=cols,
            lanes_ew=lanes_ew,
            lanes_ns=lanes_ns,
            demand_regime=regime,
            ew_block_range=(block_low, block_high),
            ns_block_range=(block_low, block_high),
            base_rate_per_portal=round(sp.base_rate_per_portal * scale, 5),
        )
        return sp

    train_specs = [
        _world(4100 + i, f"cur_tr_{i:02d}_{rows}x{cols}", rows, cols, i, i)
        for i, (rows, cols) in enumerate(train_grids)
    ]
    val_specs = [
        _world(5100 + i, f"cur_va_{i:02d}_{rows}x{cols}", rows, cols, i, i)
        for i, (rows, cols) in enumerate(val_grids)
    ]
    return train_specs, val_specs


def build_extended_eval_specs():
    """Build stratified 12-world dev_val and 12-world locked synth_test splits.

    dev_val extends the 6 curriculum val worlds (1 sym, 5 asym) with 6 new worlds
    (5 sym, 1 asym) for a balanced 6 sym / 6 asym split.
    synth_test is an unseen 12-world split (6 sym / 6 asym) held out for final
    promotion checks only (never used for CMA-ES / PPO model selection).
    """
    from dataclasses import replace

    _, cur_val = build_curriculum_specs()
    demand_tiers = [
        ("light", 0.35),
        ("moderate", 0.50),
        ("heavy", 0.70),
        ("gridlock_stress", 0.95),
    ]

    def _strat_world(seed, name, rows, cols, tier_idx, idx, symmetric):
        sp = sample_random_spec(seed, name=name)
        regime, scale = demand_tiers[tier_idx % len(demand_tiers)]
        if symmetric:
            lanes = 3 if idx % 2 == 0 else 4
            lanes_ew, lanes_ns = lanes, lanes
        else:
            lanes_ew = 4 if idx % 2 == 0 else 3
            lanes_ns = 1 if idx % 4 == 0 else (2 if idx % 4 == 1 else 3)
            if lanes_ew == lanes_ns:
                lanes_ns = 2
        block_low = 200.0 if idx % 3 == 0 else (350.0 if idx % 3 == 1 else 600.0)
        block_high = 350.0 if idx % 3 == 0 else (600.0 if idx % 3 == 1 else 850.0)
        return replace(
            sp,
            rows=rows,
            cols=cols,
            lanes_ew=lanes_ew,
            lanes_ns=lanes_ns,
            demand_regime=regime,
            ew_block_range=(block_low, block_high),
            ns_block_range=(block_low, block_high),
            base_rate_per_portal=round(sp.base_rate_per_portal * scale, 5),
        )

    extra_val_layout = [
        (4, 4, True),
        (4, 4, True),
        (5, 3, True),
        (5, 5, True),
        (6, 4, True),
        (5, 5, False),
    ]
    extra_val = [
        _strat_world(5106 + i, f"cur_va_{6 + i:02d}_{r}x{c}", r, c, i + 2, i, sym)
        for i, (r, c, sym) in enumerate(extra_val_layout)
    ]
    dev_val = list(cur_val) + extra_val

    test_layout = [
        (4, 4, True),
        (4, 4, False),
        (5, 3, True),
        (5, 3, False),
        (3, 5, True),
        (3, 5, False),
        (4, 4, True),
        (4, 4, False),
        (5, 5, True),
        (5, 5, False),
        (6, 4, True),
        (6, 4, False),
    ]
    synth_test = [
        _strat_world(6100 + i, f"cur_te_{i:02d}_{r}x{c}", r, c, i, i, sym)
        for i, (r, c, sym) in enumerate(test_layout)
    ]
    return dev_val, synth_test


def build_fast_v3_specs():
    """Mixed 4-phase & 8-phase NEMA synthetic curriculum for Fast zero-shot transfer.

    Half of train and dev_val worlds expose 8 NEMA green phases (matching real
    cities like Hangzhou/Jinan under Fast) and half expose 4 green phases
    (matching Manhattan/4-phase grids), with balanced symmetric/asymmetric lanes.
    """
    from dataclasses import replace

    base_train, _ = build_curriculum_specs()
    dev_val, _ = build_extended_eval_specs()

    train_v3 = []
    for i, sp in enumerate(base_train):
        n_ph = 8 if (i % 2 == 1) else 4
        name = f"{sp.name}_p8" if n_ph == 8 else sp.name
        train_v3.append(replace(sp, name=name, n_green_phases=n_ph))

    val_v3 = []
    for i, sp in enumerate(dev_val):
        n_ph = 8 if (i % 2 == 1) else 4
        name = f"{sp.name}_p8" if n_ph == 8 else sp.name
        val_v3.append(replace(sp, name=name, n_green_phases=n_ph))
    return train_v3, val_v3
