"""CityFlow roadnet parser and single-episode runner powered by SignalFSM."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.fsm import SignalFSM
from tinytsc.types import (
    EvalResult,
    IntersectionSpec,
    PhaseController,
    PhaseLaneMap,
    PhaseObservation,
    SignalConfig,
)

OBS_LENGTH_M = 167.0
CLOSE_LENGTH_M = 65.0
VEH_SLOT_M = 7.5
SIM_SECONDS = 3600


def parse_roadnet(
    roadnet_path: str | Path,
) -> tuple[tuple[IntersectionSpec, ...], dict[str, float]]:
    """Parse CityFlow roadnet JSON into immutable IntersectionSpec objects."""
    with open(roadnet_path, encoding="utf-8") as f:
        rn: dict[str, Any] = json.load(f)

    inter_width: dict[str, float] = {
        str(inter["id"]): float(inter.get("width", 0.0)) for inter in rn.get("intersections", [])
    }

    road_len: dict[str, float] = {}
    drivable_len: dict[str, float] = {}
    for road in rn.get("roads", []):
        pts = road.get("points", [])
        seg_len = max(
            1.0,
            sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(pts[:-1], pts[1:])),
        )
        rid = str(road["id"])
        si = str(road.get("startIntersection", ""))
        ei = str(road.get("endIntersection", ""))
        road_len[rid] = seg_len
        drivable_len[rid] = max(20.0, seg_len - inter_width.get(si, 0.0) - inter_width.get(ei, 0.0))

    specs: list[IntersectionSpec] = []
    for inter in rn.get("intersections", []):
        if inter.get("virtual", False):
            continue
        iid = str(inter["id"])
        road_links = inter.get("roadLinks", [])
        phases = inter.get("trafficLight", {}).get("lightphases", [])
        if not phases:
            continue

        yellow_idx: int | None = None
        greens: list[PhaseLaneMap] = []
        all_in: set[str] = set()

        for p_idx, ph in enumerate(phases):
            in_lanes: set[str] = set()
            out_lanes: set[str] = set()
            non_right = 0
            for rl_idx in ph["availableRoadLinks"]:
                rl = road_links[rl_idx]
                if rl.get("type") == "turn_right":
                    continue
                non_right += 1
                for ll in rl["laneLinks"]:
                    in_lanes.add(f"{rl['startRoad']}_{ll['startLaneIndex']}")
                    out_lanes.add(f"{rl['endRoad']}_{ll['endLaneIndex']}")

            if non_right == 0 and yellow_idx is None:
                yellow_idx = p_idx
            elif non_right > 0:
                in_t = tuple(sorted(in_lanes))
                out_t = tuple(sorted(out_lanes))
                scale = len(in_t) / max(1, len(out_t))
                out_cap = sum(
                    max(1.0, drivable_len.get(lane.rsplit("_", 1)[0], 300.0) / VEH_SLOT_M)
                    for lane in out_t
                )
                greens.append(
                    PhaseLaneMap(
                        phase_id=p_idx,
                        in_lanes=in_t,
                        out_lanes=out_t,
                        out_capacity_veh=out_cap,
                        in_out_scale=scale,
                    )
                )
                all_in.update(in_t)

        if not greens:
            continue

        specs.append(
            IntersectionSpec(
                intersection_id=iid,
                yellow_phase_id=0 if yellow_idx is None else yellow_idx,
                green_phases=tuple(greens),
                all_in_lanes=tuple(sorted(all_in)),
            )
        )

    return tuple(specs), road_len


def evaluate_episode(
    scenario_dir: str | Path,
    roadnet_file: str,
    flow_file: str,
    controller: PhaseController,
    min_green_seconds: int,
    decision_interval_seconds: int,
    yellow_seconds: int = 5,
    max_green_seconds: int | None = None,
    tag: str = "eval",
    dataset: str = "unknown",
    sim_seconds: int = SIM_SECONDS,
) -> EvalResult:
    """Run one CityFlow episode using the verified per-intersection SignalFSM."""
    import cityflow  # Local import so unit tests run without CityFlow installed.

    abs_dir = os.path.abspath(str(scenario_dir)) + "/"
    specs, road_len = parse_roadnet(os.path.join(abs_dir, roadnet_file))

    cfg_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(
                {
                    "interval": 1.0,
                    "seed": 0,
                    "dir": abs_dir,
                    "roadnetFile": roadnet_file,
                    "flowFile": flow_file,
                    "rlTrafficLight": True,
                    "laneChange": True,
                    "saveReplay": False,
                },
                tf,
            )
            cfg_path = tf.name

        eng = cityflow.Engine(cfg_path, thread_num=1)

        fsms: list[SignalFSM] = []
        last_served: list[list[float]] = []
        for spec in specs:
            fsm = SignalFSM(
                SignalConfig(
                    num_phases=len(spec.green_phases),
                    min_green_seconds=min_green_seconds,
                    decision_interval_seconds=decision_interval_seconds,
                    yellow_seconds=yellow_seconds,
                    max_green_seconds=max_green_seconds,
                )
            )
            fsms.append(fsm)
            last_served.append([0.0] * len(spec.green_phases))
            eng.set_tl_phase(spec.intersection_id, spec.green_phases[0].phase_id)

        q_samples: list[float] = []

        for step in range(sim_seconds):
            due_indices = [
                i
                for i, fsm in enumerate(fsms)
                if fsm.is_decision_due() or fsm.is_max_green_reached()
            ]

            if due_indices or step % 30 == 0:
                lw = eng.get_lane_waiting_vehicle_count()
                if step % 30 == 0:
                    total_q = sum(
                        float(sum(lw.get(lane, 0) for lane in spec.all_in_lanes)) for spec in specs
                    )
                    q_samples.append(total_q / max(1, len(specs)))

                if due_indices:
                    lv = eng.get_lane_vehicles()
                    v_dist = eng.get_vehicle_distance()
                    v_spd = eng.get_vehicle_speed()

                    lane_near: dict[str, int] = {}
                    lane_eta: dict[str, float] = {}
                    lane_close: dict[str, int] = {}
                    lane_all: dict[str, int] = {}

                    for lane, vehs in lv.items():
                        if not vehs:
                            continue
                        valid = [v for v in vehs if not v.endswith("_shadow")]
                        lane_all[lane] = len(valid)
                        rlen = road_len.get(lane.rsplit("_", 1)[0], 300.0)
                        near_cut = rlen - OBS_LENGTH_M
                        close_cut = rlen - CLOSE_LENGTH_M
                        n_near = 0
                        n_close = 0
                        eta_sum = 0.0
                        for v in valid:
                            if v_spd.get(v, 0.0) >= 0.1:
                                dist = v_dist.get(v, 0.0)
                                if dist >= near_cut:
                                    n_near += 1
                                    rem_m = max(0.0, rlen - dist)
                                    eta_sum += max(0.0, 1.0 - rem_m / OBS_LENGTH_M)
                                    if dist >= close_cut:
                                        n_close += 1
                        lane_near[lane] = n_near
                        lane_eta[lane] = eta_sum
                        lane_close[lane] = n_close

                    for idx in due_indices:
                        spec = specs[idx]
                        fsm = fsms[idx]
                        cur_pos = fsm.phase
                        last_served[idx][cur_pos] = float(step)

                        obs_list: list[PhaseObservation] = []
                        for p_pos, pmap in enumerate(spec.green_phases):
                            in_w = float(sum(lw.get(l, 0) for l in pmap.in_lanes))
                            out_w = pmap.in_out_scale * float(
                                sum(lw.get(l, 0) for l in pmap.out_lanes)
                            )
                            near_r = float(sum(lane_near.get(l, 0) for l in pmap.in_lanes))
                            eta_r = float(sum(lane_eta.get(l, 0) for l in pmap.in_lanes))
                            close_r = float(sum(lane_close.get(l, 0) for l in pmap.in_lanes))
                            out_tot = float(sum(lane_all.get(l, 0) for l in pmap.out_lanes))
                            occ = min(1.5, out_tot / max(1.0, pmap.out_capacity_veh))
                            age_s = (
                                0.0 if p_pos == cur_pos else float(step - last_served[idx][p_pos])
                            )

                            obs_list.append(
                                PhaseObservation(
                                    phase_pos=p_pos,
                                    in_waiting=in_w,
                                    out_waiting=out_w,
                                    near_running=near_r,
                                    eta_weighted_running=eta_r,
                                    close_running=close_r,
                                    out_total_veh=pmap.in_out_scale * out_tot,
                                    out_occupancy=occ,
                                    is_current=(p_pos == cur_pos),
                                    age_seconds=age_s,
                                )
                            )

                        chosen = controller.select_phase(tuple(obs_list), cur_pos)
                        if fsm.request_switch(chosen):
                            eng.set_tl_phase(spec.intersection_id, spec.yellow_phase_id)

            eng.next_step()

            for idx, fsm in enumerate(fsms):
                completed_yellow = fsm.tick()
                if completed_yellow:
                    spec = specs[idx]
                    last_served[idx][fsm.phase] = float(step + 1)
                    eng.set_tl_phase(spec.intersection_id, spec.green_phases[fsm.phase].phase_id)

        n_all = len(eng.get_vehicles(include_waiting=True))
        n_active = len(eng.get_vehicles(include_waiting=False))
        return EvalResult(
            tag=tag,
            dataset=dataset,
            cf_att=float(eng.get_average_travel_time()),
            aql_per_inter=float(np.mean(q_samples)) if q_samples else 0.0,
            spw=int(n_all - n_active),
            switches=sum(fsm.total_switches for fsm in fsms),
        )
    finally:
        if cfg_path and os.path.exists(cfg_path):
            os.remove(cfg_path)
