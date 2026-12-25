"""Local feature extraction for the ResSet actor.

Inputs are computed from CityFlow lane queries for one intersection only; no
other intersection's state is read.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tinytsc.types import IntersectionSpec

OBS_LENGTH_M = 167.0
FAR_LENGTH_M = 330.0
VEH_SLOT_M = 7.5
DEFAULT_VMAX = 15.0


def build_phase_relations(spec: IntersectionSpec) -> np.ndarray:
    """Deterministic 4-type phase relation matrix R[p, q] in {0,1,2,3}.

    0 = self, 1 = shared incoming lane (partial overlap), 2 = shared outgoing lane
    (conflict), 3 = disjoint/compatible. Shape [P, P], dtype int8.
    """
    n = len(spec.green_phases)
    in_sets = [set(p.in_lanes) for p in spec.green_phases]
    out_sets = [set(p.out_lanes) for p in spec.green_phases]
    rel = np.full((n, n), 3, dtype=np.int8)
    for p in range(n):
        for q in range(n):
            if p == q:
                rel[p, q] = 0
            elif in_sets[p] & in_sets[q]:
                rel[p, q] = 1
            elif out_sets[p] & out_sets[q]:
                rel[p, q] = 2
            else:
                rel[p, q] = 3
    return rel


def _lane_snapshot(
    lw: Any,
    lv: Any,
    v_dist: Any,
    v_spd: Any,
    lane: str,
    road_len: dict[str, float],
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if lane in cache:
        return cache[lane]
    road = lane.rsplit("_", 1)[0]
    rlen = float(road_len.get(road, 300.0))
    vehs = [v for v in lv.get(lane, ()) if not str(v).endswith("_shadow")]
    q = float(lw.get(lane, 0))
    n_veh = len(vehs)
    spd_sum = 0.0
    b0 = b1 = b2 = b3 = 0
    eta_sum = 0.0
    for v in vehs:
        sp = float(v_spd.get(v, 0.0))
        spd_sum += sp
        if sp >= 0.1:
            d = max(0.0, rlen - float(v_dist.get(v, 0.0)))
            if d <= FAR_LENGTH_M:
                if d <= 45.0:
                    b0 += 1
                    eta_sum += 1.0 - d / OBS_LENGTH_M
                elif d <= 100.0:
                    b1 += 1
                    eta_sum += 1.0 - d / OBS_LENGTH_M
                elif d <= OBS_LENGTH_M:
                    b2 += 1
                    eta_sum += 1.0 - d / OBS_LENGTH_M
                else:
                    b3 += 1
    snap = {
        "q": q,
        "n": n_veh,
        "mean_speed": (spd_sum / n_veh) if n_veh else 0.0,
        "bands": (b0, b1, b2, b3),
        "eta_running": eta_sum,
    }
    cache[lane] = snap
    return snap


def _norm_log(x: float, scale: float = 3.0) -> float:
    return float(np.log1p(max(0.0, x)) / scale)


def extract_intersection_features(
    eng: Any,
    spec: IntersectionSpec,
    road_len: dict[str, float],
    *,
    cur_phase_pos: int,
    step: int,
    last_served: list[float],
    green_elapsed: int,
    prev_q: dict[str, float],
    prev_occ: dict[str, float],
    decision_interval: int,
    min_green: int,
    yellow: int,
    fov_in: float = OBS_LENGTH_M,
    fov_out: float = OBS_LENGTH_M,
    anchor_params: dict[str, float] | None = None,
    snap_state: tuple[Any, Any, Any, Any] | None = None,
    lane_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract per-phase padded lane sets + phase features + ``kin`` dict for one intersection.

    Returns dict with keys:
      ``in_feats`` [P,L_in,9], ``in_mask`` [P,L_in], ``out_feats`` [P,L_out,4],
      ``out_mask`` [P,L_out], ``phase_feats`` [P,12], ``anchor`` [P],
      ``lane_q`` {lane: q}, ``lane_occ`` {lane: occ}, ``kin`` (``KinematicObs``).
    """
    ap = anchor_params or {}
    w_run = float(ap.get("w_run", 1.0))
    w_out = float(ap.get("w_out", 1.0))
    w_out_tot = float(ap.get("w_out_tot", 0.0))
    w_max_lane = float(ap.get("w_max_lane", 0.0))
    w_stay = float(ap.get("w_stay", 0.0))
    w_close_stay = float(ap.get("w_close_stay", 0.0))
    occ_brake = float(ap.get("occ_brake", 0.0))
    occ_thresh = float(ap.get("occ_thresh", 0.70))

    if snap_state is not None:
        lw, lv, v_dist, v_spd = snap_state
    else:
        lw = eng.get_lane_waiting_vehicle_count()
        lv = eng.get_lane_vehicles()
        v_dist = eng.get_vehicle_distance()
        v_spd = eng.get_vehicle_speed()
    cache: dict[str, dict[str, Any]] = lane_cache if lane_cache is not None else {}
    n_phases = len(spec.green_phases)
    max_in = max(1, max((len(p.in_lanes) for p in spec.green_phases), default=1))
    max_out = max(1, max((len(p.out_lanes) for p in spec.green_phases), default=1))
    in_feats = np.zeros((n_phases, max_in, 9), dtype=np.float32)
    in_mask = np.zeros((n_phases, max_in), dtype=bool)
    out_feats = np.zeros((n_phases, max_out, 4), dtype=np.float32)
    out_mask = np.zeros((n_phases, max_out), dtype=bool)
    phase_feats = np.zeros((n_phases, 12), dtype=np.float32)
    anchor = np.zeros(n_phases, dtype=np.float32)
    kin_in_q = np.zeros((n_phases, max_in), dtype=np.float32)
    kin_in_bands = np.zeros((n_phases, max_in, 4), dtype=np.float32)
    kin_in_speed = np.zeros((n_phases, max_in), dtype=np.float32)
    kin_in_dq = np.zeros((n_phases, max_in), dtype=np.float32)
    kin_out_q = np.zeros((n_phases, max_out), dtype=np.float32)
    kin_out_n = np.zeros((n_phases, max_out), dtype=np.float32)
    kin_out_cap = np.zeros((n_phases, max_out), dtype=np.float32)
    kin_out_speed = np.zeros((n_phases, max_out), dtype=np.float32)
    kin_age = np.zeros(n_phases, dtype=np.float32)
    kin_scale = np.zeros(n_phases, dtype=np.float32)
    lane_q: dict[str, float] = {}
    lane_occ: dict[str, float] = {}

    for p_pos, pmap in enumerate(spec.green_phases):
        in_snaps = [
            _lane_snapshot(lw, lv, v_dist, v_spd, lane, road_len, cache) for lane in pmap.in_lanes
        ]
        out_snaps = [
            _lane_snapshot(lw, lv, v_dist, v_spd, lane, road_len, cache) for lane in pmap.out_lanes
        ]
        in_q = [s["q"] for s in in_snaps]
        out_q = [s["q"] for s in out_snaps]
        out_total = [s["n"] for s in out_snaps]

        scale = pmap.in_out_scale
        in_w = float(sum(in_q))
        out_w = scale * float(sum(out_q))
        near_r = float(sum(sum(s["bands"][:3]) for s in in_snaps))
        close_r = float(sum(s["eta_running"] for s in in_snaps))
        out_tot_raw = float(sum(out_total))
        out_tot = scale * out_tot_raw
        occ = min(1.5, out_tot_raw / max(1.0, pmap.out_capacity_veh))
        lane_max_in = max(in_q) if in_q else 0.0
        excess = max(0.0, occ - occ_thresh)
        spill = occ_brake * excess * excess * (in_w + near_r)
        stay = (w_stay + w_close_stay * close_r) if p_pos == cur_phase_pos else 0.0
        a = in_w + w_run * near_r - w_out * out_w - w_out_tot * out_tot - spill + stay
        if w_max_lane:
            a -= w_max_lane * lane_max_in
        anchor[p_pos] = a

        for li, (lane, snap) in enumerate(zip(pmap.in_lanes, in_snaps)):
            kin_in_q[p_pos, li] = snap["q"]
            kin_in_bands[p_pos, li] = snap["bands"]
            kin_in_speed[p_pos, li] = min(1.0, snap["mean_speed"] / DEFAULT_VMAX)
            kin_in_dq[p_pos, li] = float(
                np.clip(snap["q"] - prev_q.get(lane, snap["q"]), -10.0, 10.0)
            )
        for li, (lane, snap) in enumerate(zip(pmap.out_lanes, out_snaps)):
            kin_out_q[p_pos, li] = snap["q"]
            kin_out_n[p_pos, li] = snap["n"]
            kin_out_cap[p_pos, li] = max(
                1.0, road_len.get(lane.rsplit("_", 1)[0], 300.0) / VEH_SLOT_M
            )
            kin_out_speed[p_pos, li] = min(1.0, snap["mean_speed"] / DEFAULT_VMAX)
        kin_scale[p_pos] = scale

        # per incoming lane features (9)
        for li, (lane, snap) in enumerate(zip(pmap.in_lanes, in_snaps)):
            in_mask[p_pos, li] = True
            in_feats[p_pos, li] = [
                _norm_log(snap["q"]),
                _norm_log(snap["bands"][0]),
                _norm_log(snap["bands"][1]),
                _norm_log(snap["bands"][2]),
                _norm_log(snap["bands"][3]),
                snap["eta_running"] / 10.0,
                min(1.5, snap["n"] / max(1.0, 300.0 / VEH_SLOT_M)),
                snap["mean_speed"] / DEFAULT_VMAX,
                float(np.clip((snap["q"] - prev_q.get(lane, 0.0)) / 5.0, -2.0, 2.0)),
            ]
            lane_q[lane] = snap["q"]
            lane_occ[lane] = min(1.5, snap["n"] / max(1.0, 300.0 / VEH_SLOT_M))

        # per outgoing lane features (4)
        for li, (lane, snap) in enumerate(zip(pmap.out_lanes, out_snaps)):
            out_mask[p_pos, li] = True
            out_occ = min(1.5, snap["n"] / max(1.0, 300.0 / VEH_SLOT_M))
            out_feats[p_pos, li] = [
                _norm_log(snap["q"]),
                out_occ,
                snap["mean_speed"] / DEFAULT_VMAX,
                float(np.clip(out_occ - prev_occ.get(lane, 0.0), -1.0, 1.0)),
            ]
            lane_occ[lane] = out_occ

        age = float(step - last_served[p_pos]) if 0 <= p_pos < len(last_served) else 0.0
        kin_age[p_pos] = age
        mean_q = float(np.mean(in_q)) if in_q else 0.0
        phase_feats[p_pos] = [
            float(np.sign(a) * np.log1p(abs(a)) / 3.0),
            float((lane_max_in - mean_q) / (mean_q + 1.0)) if in_q else 0.0,
            float(len(pmap.in_lanes) / 4.0),
            1.0 if p_pos == cur_phase_pos else 0.0,
            float(min(green_elapsed / 30.0, 2.5)),
            float(min(age / 60.0, 3.0)),
            float(np.log1p(in_w * min(age / 30.0, 4.0)) / 4.0),
            float(decision_interval / 30.0),
            float(min_green / 30.0),
            float(yellow / max(1.0, float(max(decision_interval, yellow)))),
            float(fov_in / OBS_LENGTH_M),
            float(fov_out / OBS_LENGTH_M),
        ]

    return {
        "in_feats": in_feats,
        "in_mask": in_mask,
        "out_feats": out_feats,
        "out_mask": out_mask,
        "phase_feats": phase_feats,
        "anchor": anchor,
        "lane_q": lane_q,
        "lane_occ": lane_occ,
        "kin": {
            "in_q": kin_in_q,
            "in_bands": kin_in_bands,
            "in_speed": kin_in_speed,
            "in_dq": kin_in_dq,
            "in_mask": in_mask,
            "out_q": kin_out_q,
            "out_n": kin_out_n,
            "out_cap": kin_out_cap,
            "out_speed": kin_out_speed,
            "out_mask": out_mask,
            "age": kin_age,
            "scale": kin_scale,
            "cur": int(cur_phase_pos),
            "green_elapsed": float(green_elapsed),
            "min_green": float(min_green),
        },
    }
