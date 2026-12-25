"""CityFlow rollout engine for TinyTSC: features, rewards, transitions, metrics.

One process runs one episode. Every intersection is driven through the formally
verified ``SignalFSM``; nothing here touches cross-intersection state at
inference time (neighbour stats exist only for offline critic training).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.anchor import resolve_anchor
from tinytsc.controllers import FixedTimeController
from tinytsc.features import (
    OBS_LENGTH_M,
    build_phase_relations,
    extract_intersection_features,
)
from tinytsc.fsm import SignalFSM
from tinytsc.runner import parse_roadnet
from tinytsc.types import IntersectionSpec, PhaseObservation, SignalConfig

VEH_SLOT_M = 7.5
AQL_SAMPLE_SECONDS = 30


@dataclass(frozen=True)
class Protocol:
    name: str
    min_green: int
    interval: int
    yellow: int
    max_phases: int | None = None


PROTOCOLS: dict[str, Protocol] = {
    "fast": Protocol("fast", 10, 2, 5, None),
    "native": Protocol("native", 30, 30, 5, 4),
}


@dataclass
class NodeGeometry:
    spec: IntersectionSpec
    relations: np.ndarray
    all_in: tuple[str, ...]
    out_lanes: tuple[str, ...]
    lane_cap: dict[str, float]
    phase_in: tuple[tuple[str, ...], ...]
    phase_out: tuple[tuple[str, ...], ...]
    phase_scale: tuple[float, ...]
    neighbors: tuple[str, ...] = ()


def parse_neighbors(roadnet_path: str | Path) -> dict[str, tuple[str, ...]]:
    """1-hop intersection adjacency from road start/end endpoints."""
    with open(roadnet_path, encoding="utf-8") as f:
        rn: dict[str, Any] = json.load(f)
    virtual = {str(i["id"]): bool(i.get("virtual", False)) for i in rn.get("intersections", [])}
    adj: dict[str, set[str]] = {}
    for road in rn.get("roads", []):
        a = str(road.get("startIntersection", ""))
        b = str(road.get("endIntersection", ""))
        if not a or not b or a == b:
            continue
        if virtual.get(a, True) or virtual.get(b, True):
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return {k: tuple(sorted(v)) for k, v in adj.items()}


def parse_geometries(
    roadnet_path: str | Path, protocol: Protocol
) -> tuple[dict[str, NodeGeometry], dict[str, float]]:
    specs, road_len = parse_roadnet(roadnet_path)
    neighbors = parse_neighbors(roadnet_path)
    geoms: dict[str, NodeGeometry] = {}
    for spec in specs:
        if protocol.max_phases is not None:
            spec = replace(spec, green_phases=spec.green_phases[: protocol.max_phases])
        out_union: list[str] = []
        for pmap in spec.green_phases:
            for lane in pmap.out_lanes:
                if lane not in out_union:
                    out_union.append(lane)
        lane_cap = {
            lane: max(1.0, road_len.get(lane.rsplit("_", 1)[0], 300.0) / VEH_SLOT_M)
            for lane in list(spec.all_in_lanes) + out_union
        }
        geoms[spec.intersection_id] = NodeGeometry(
            spec=spec,
            relations=build_phase_relations(spec),
            all_in=spec.all_in_lanes,
            out_lanes=tuple(out_union),
            lane_cap=lane_cap,
            phase_in=tuple(p.in_lanes for p in spec.green_phases),
            phase_out=tuple(p.out_lanes for p in spec.green_phases),
            phase_scale=tuple(p.in_out_scale for p in spec.green_phases),
            neighbors=neighbors.get(spec.intersection_id, ()),
        )
    return geoms, road_len


@dataclass
class NodeTrajectory:
    """Time-ordered RL decisions for one intersection within one episode."""

    iid: str
    protocol: str
    in_feats: np.ndarray
    in_mask: np.ndarray
    out_feats: np.ndarray
    out_mask: np.ndarray
    phase_feats: np.ndarray
    anchor: np.ndarray
    relations: np.ndarray
    actions: np.ndarray
    phys_actions: np.ndarray
    rewards: np.ndarray
    local_stats: np.ndarray
    nbr_stats: np.ndarray
    next_targets: np.ndarray
    dt: float = 0.0

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


@dataclass
class RolloutOutput:
    trajectories: dict[str, NodeTrajectory] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    per_node_aql: dict[str, float] = field(default_factory=dict)


@dataclass
class _Pending:
    in_feats: np.ndarray
    in_mask: np.ndarray
    out_feats: np.ndarray
    out_mask: np.ndarray
    phase_feats: np.ndarray
    anchor: np.ndarray
    action: int
    phys_action: int
    local_stats: np.ndarray
    nbr_stats: np.ndarray
    is_switch: bool
    reward: float = 0.0
    next_targets: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))


GAMMA_1S = 0.995


def _node_moment(
    geom: NodeGeometry,
    lw: Mapping[str, Any],
    lane_count: Mapping[str, int],
    lane_near: Mapping[str, int] | None = None,
) -> tuple[float, float, float]:
    """(queue per in-lane, near-running per in-lane, worst exit occupancy)."""
    n_in = max(1, len(geom.all_in))
    q_in = sum(float(lw.get(l, 0)) for l in geom.all_in)
    near = sum(lane_near.get(l, 0) for l in geom.all_in) if lane_near is not None else 0
    o_max = 0.0
    for lane in geom.out_lanes:
        occ = lane_count.get(lane, 0) / geom.lane_cap.get(lane, 40.0)
        if occ > o_max:
            o_max = occ
    return q_in / n_in, near / n_in, o_max


def _build_phase_observations(
    geom: NodeGeometry,
    lw: Mapping[str, Any],
    lane_near: Mapping[str, int],
    lane_eta: Mapping[str, float],
    lane_close: Mapping[str, int],
    lane_all: Mapping[str, int],
    step: int,
    cur_pos: int,
    last_served: Sequence[float],
    green_elapsed: float = 0.0,
) -> tuple[PhaseObservation, ...]:
    out: list[PhaseObservation] = []
    for p_pos, pmap in enumerate(geom.spec.green_phases):
        in_w = float(sum(float(lw.get(l, 0)) for l in pmap.in_lanes))
        out_w = pmap.in_out_scale * float(sum(float(lw.get(l, 0)) for l in pmap.out_lanes))
        near_r = float(sum(lane_near.get(l, 0) for l in pmap.in_lanes))
        eta_r = float(sum(lane_eta.get(l, 0.0) for l in pmap.in_lanes))
        close_r = float(sum(lane_close.get(l, 0) for l in pmap.in_lanes))
        out_tot = float(sum(lane_all.get(l, 0) for l in pmap.out_lanes))
        occ = min(1.5, out_tot / max(1.0, pmap.out_capacity_veh))
        age_s = float(green_elapsed) if p_pos == cur_pos else float(step - last_served[p_pos])
        out.append(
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
    return tuple(out)


def _lane_bands(
    lv: Mapping[str, list[str]],
    v_dist: Mapping[str, float],
    v_spd: Mapping[str, float],
    road_len: Mapping[str, float],
) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, int]]:
    lane_near: dict[str, int] = {}
    lane_eta: dict[str, float] = {}
    lane_close: dict[str, int] = {}
    lane_all: dict[str, int] = {}
    for lane, vehs in lv.items():
        if not vehs:
            continue
        valid = [v for v in vehs if not str(v).endswith("_shadow")]
        lane_all[lane] = len(valid)
        rlen = float(road_len.get(lane.rsplit("_", 1)[0], 300.0))
        near_cut = rlen - OBS_LENGTH_M
        close_cut = rlen - 65.0
        nn = 0
        nc = 0
        eta = 0.0
        for v in valid:
            if float(v_spd.get(v, 0.0)) >= 0.1 and float(v_dist.get(v, 0.0)) >= near_cut:
                nn += 1
                rem = max(0.0, rlen - float(v_dist.get(v, 0.0)))
                eta += max(0.0, 1.0 - rem / OBS_LENGTH_M)
                if float(v_dist.get(v, 0.0)) >= close_cut:
                    nc += 1
        lane_near[lane] = nn
        lane_eta[lane] = eta
        lane_close[lane] = nc
    return lane_near, lane_eta, lane_close, lane_all


def _neighbor_stats(last_local_stats: Mapping[str, np.ndarray], nbrs: Sequence[str]) -> np.ndarray:
    out = np.zeros(8, dtype=np.float32)
    if not nbrs:
        return out
    stacked = np.stack([last_local_stats.get(j, np.zeros(6, dtype=np.float32))[:4] for j in nbrs])
    out[:4] = stacked.mean(axis=0)
    out[4:] = stacked.max(axis=0)
    return out


def _reward_node_sets(
    geoms: Mapping[str, NodeGeometry], rl_ids: set[str]
) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    nodes: set[str] = set()
    nbrs_of: dict[str, tuple[str, ...]] = {}
    for iid in rl_ids:
        if iid not in geoms:
            continue
        nb = tuple(j for j in geoms[iid].neighbors if j in geoms)
        nbrs_of[iid] = nb
        nodes.add(iid)
        nodes.update(nb)
    return sorted(nodes), nbrs_of


def run_rollout(
    *,
    scenario_dir: str | Path,
    roadnet_file: str,
    flow_file: str,
    protocol: Protocol,
    rl_ids: set[str],
    rl_policy: Any | None = None,
    bg_controller: Any | None = None,
    anchor_params: Mapping[str, float] | None = None,
    sim_seconds: int = 1800,
    seed: int = 0,
    fov_in: float = OBS_LENGTH_M,
    fov_out: float = OBS_LENGTH_M,
    collect: bool = True,
    eval_p95: bool = False,
    fixed_green_seconds: int | None = None,
    audit_reward: bool = False,
    reward_kind: str = "flow",
) -> RolloutOutput:
    """Run one CityFlow episode and return RL trajectories plus episode metrics."""
    import cityflow  # imported lazily so unit tests run without CityFlow

    abs_dir = os.path.abspath(str(scenario_dir)) + "/"
    anchor_resolved = resolve_anchor(anchor_params, protocol)
    geoms, road_len = parse_geometries(os.path.join(abs_dir, roadnet_file), protocol)
    inter_ids = list(geoms.keys())
    n_steps = int(sim_seconds)

    cfg_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(
                {
                    "interval": 1.0,
                    "seed": int(seed),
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

        fsms: dict[str, SignalFSM] = {}
        last_served: dict[str, list[float]] = {}
        for iid in inter_ids:
            spec = geoms[iid].spec
            n_phases = len(spec.green_phases)
            is_fixed_bg = iid not in rl_ids and isinstance(bg_controller, FixedTimeController)
            fsms[iid] = SignalFSM(
                SignalConfig(
                    num_phases=n_phases,
                    min_green_seconds=(
                        fixed_green_seconds
                        if is_fixed_bg and fixed_green_seconds is not None
                        else protocol.min_green
                    ),
                    decision_interval_seconds=protocol.interval,
                    yellow_seconds=protocol.yellow,
                    max_green_seconds=(
                        fixed_green_seconds
                        if is_fixed_bg and fixed_green_seconds is not None
                        else None
                    ),
                )
            )
            last_served[iid] = [0.0] * n_phases
            eng.set_tl_phase(iid, spec.green_phases[0].phase_id)

        reward_nodes, nbrs_of = _reward_node_sets(geoms, rl_ids)
        # Per-second discounted semi-MDP rewards:
        #   R_flow:  (D_1s - 0.5*dQ_1s) / n_in
        #   R_delay: -(Q_1s + 0.35*N_slow) / n_in - 1.0*max(0, o_max-0.78)^2
        # Each decision reward is sum_tau gamma1^(tau - t_k) * r_1s(tau).
        acc_flow: dict[str, float] = {iid: 0.0 for iid in reward_nodes}
        acc_delay: dict[str, float] = {iid: 0.0 for iid in reward_nodes}
        ep_flow: dict[str, float] = {iid: 0.0 for iid in reward_nodes}
        ep_delay: dict[str, float] = {iid: 0.0 for iid in reward_nodes}
        prev_q_sec: dict[str, float] = {iid: 0.0 for iid in reward_nodes}
        interval_start: dict[str, int] = {iid: 0 for iid in reward_nodes}
        prev_q: dict[str, dict[str, float]] = {iid: {} for iid in inter_ids}
        prev_occ: dict[str, dict[str, float]] = {iid: {} for iid in inter_ids}
        pending: dict[str, _Pending | None] = {iid: None for iid in inter_ids}
        records: dict[str, list[_Pending]] = {iid: [] for iid in rl_ids}
        prev_in_vehicles: dict[str, set[str]] = {iid: set() for iid in reward_nodes}
        last_local_stats: dict[str, np.ndarray] = {
            iid: np.zeros(6, dtype=np.float32) for iid in inter_ids
        }
        q_samples: list[float] = []
        node_q: dict[str, float] = {iid: 0.0 for iid in inter_ids}

        def take_interval_reward(iid: str, step_now: int) -> float:
            """Per-second discounted sem-MDP reward for the elapsed interval."""
            flow = acc_flow[iid]
            delay = acc_delay[iid]
            ep_flow[iid] += flow
            ep_delay[iid] += delay
            acc_flow[iid] = 0.0
            acc_delay[iid] = 0.0
            interval_start[iid] = step_now
            return float(delay if reward_kind == "delay" else flow)

        n_samples = 0
        arrivals: dict[str, int] = {}
        trip_times: list[float] = []
        active_vehicles: set[str] = set()

        for step in range(n_steps):
            due = [
                iid
                for iid in inter_ids
                if fsms[iid].is_decision_due() or fsms[iid].is_max_green_reached()
            ]
            sample_aql = step % AQL_SAMPLE_SECONDS == 0
            lw = eng.get_lane_waiting_vehicle_count() if (due or collect or sample_aql) else {}
            lv = eng.get_lane_vehicles() if (due or collect) else {}
            lane_count = (
                {
                    lane: len([v for v in vehs if not str(v).endswith("_shadow")])
                    for lane, vehs in lv.items()
                }
                if collect
                else {}
            )

            if sample_aql:
                for iid in inter_ids:
                    node_q[iid] += float(sum(float(lw.get(l, 0)) for l in geoms[iid].all_in))
                n_samples += 1
                total_q = sum(
                    float(sum(float(lw.get(l, 0)) for l in geoms[i].all_in)) for i in inter_ids
                )
                q_samples.append(total_q / max(1, len(inter_ids)))

            if collect:
                need_slow = reward_kind == "delay" or audit_reward
                spd_sec = eng.get_vehicle_speed() if need_slow else {}
                for iid in reward_nodes:
                    geom = geoms[iid]
                    cur_ids: set[str] = set()
                    for lane in geom.all_in:
                        for v in lv.get(lane, ()):
                            if not str(v).endswith("_shadow"):
                                cur_ids.add(str(v))
                    cleared = float(len(prev_in_vehicles[iid] - cur_ids))
                    prev_in_vehicles[iid] = cur_ids
                    n_in = max(1, len(geom.all_in))
                    q_now = sum(float(lw.get(l, 0)) for l in geom.all_in)
                    dq_sec = q_now - prev_q_sec[iid]
                    prev_q_sec[iid] = q_now
                    w = GAMMA_1S ** (step - interval_start[iid])
                    acc_flow[iid] += w * (cleared - 0.5 * dq_sec) / n_in
                    if need_slow:
                        n_slow = 0
                        for lane in geom.all_in:
                            for v in lv.get(lane, ()):
                                if (
                                    not str(v).endswith("_shadow")
                                    and float(spd_sec.get(v, 0.0)) < 3.0
                                ):
                                    n_slow += 1
                        o_max_sec = 0.0
                        for lane in geom.out_lanes:
                            occ = lane_count.get(lane, 0) / geom.lane_cap.get(lane, 40.0)
                            if occ > o_max_sec:
                                o_max_sec = occ
                        acc_delay[iid] += w * (
                            -(q_now + 0.35 * n_slow) / n_in - 1.0 * max(0.0, o_max_sec - 0.78) ** 2
                        )

            if due:
                rl_due = [iid for iid in due if iid in rl_ids]
                bg_due = [iid for iid in due if iid not in rl_ids]
                v_dist = eng.get_vehicle_distance()
                v_spd = eng.get_vehicle_speed()
                snap_state = (lw, lv, v_dist, v_spd)
                tick_lane_cache: dict[str, dict[str, Any]] = {}
                if bg_due or collect:
                    lane_near, lane_eta, lane_close, lane_all = _lane_bands(
                        lv, v_dist, v_spd, road_len
                    )
                else:
                    lane_near, lane_eta, lane_close, lane_all = {}, {}, {}, {}
                for iid in due:
                    last_served[iid][fsms[iid].phase] = float(step)

                if rl_due and rl_policy is not None:
                    requests: list[dict[str, Any]] = []
                    feats_list: list[dict[str, np.ndarray]] = []
                    for iid in rl_due:
                        geom = geoms[iid]
                        fsm = fsms[iid]
                        feats = extract_intersection_features(
                            eng,
                            geom.spec,
                            road_len,
                            cur_phase_pos=fsm.phase,
                            step=step,
                            last_served=last_served[iid],
                            green_elapsed=fsm.green_elapsed_seconds,
                            prev_q=prev_q[iid],
                            prev_occ=prev_occ[iid],
                            decision_interval=protocol.interval,
                            min_green=protocol.min_green,
                            yellow=protocol.yellow,
                            fov_in=fov_in,
                            fov_out=fov_out,
                            anchor_params=anchor_resolved,
                            snap_state=snap_state,
                            lane_cache=tick_lane_cache,
                        )
                        requests.append(
                            {
                                "iid": iid,
                                "in_feats": feats["in_feats"],
                                "in_mask": feats["in_mask"],
                                "out_feats": feats["out_feats"],
                                "out_mask": feats["out_mask"],
                                "phase_feats": feats["phase_feats"],
                                "anchor": feats["anchor"],
                                "relations": geom.relations,
                                "cur_pos": fsm.phase,
                                "step": step,
                                "kin": feats["kin"],
                            }
                        )
                        feats_list.append(feats)
                    responses = rl_policy.act_batch(requests)
                    for iid, resp, feats in zip(rl_due, responses, feats_list):
                        geom = geoms[iid]
                        fsm = fsms[iid]
                        action = int(resp["action"])
                        phys_action = int(resp.get("phys_action", action))
                        cur_pos = fsm.phase
                        switched = fsm.request_switch(action)
                        prev_q[iid] = feats["lane_q"]
                        prev_occ[iid] = feats["lane_occ"]
                        if switched:
                            eng.set_tl_phase(iid, geom.spec.yellow_phase_id)
                        if collect:
                            q_rel, near_rel, o_max = _node_moment(geom, lw, lane_count, lane_near)
                            prev = pending[iid]
                            if prev is not None:
                                prev.reward = take_interval_reward(iid, step)
                                prev.next_targets = np.array(
                                    [q_rel, near_rel, o_max], dtype=np.float32
                                )
                                records[iid].append(prev)
                            else:
                                # Discard pre-decision warmup reward and anchor interval_start at first decision.
                                take_interval_reward(iid, step)
                            local_stats = np.array(
                                [
                                    q_rel,
                                    near_rel,
                                    o_max,
                                    1.0 if action != cur_pos else 0.0,
                                    protocol.interval / 30.0,
                                    fsm.green_elapsed_seconds / 60.0,
                                ],
                                dtype=np.float32,
                            )
                            last_local_stats[iid] = local_stats
                            pending[iid] = _Pending(
                                in_feats=feats["in_feats"].astype(np.float16),
                                in_mask=feats["in_mask"].copy(),
                                out_feats=feats["out_feats"].astype(np.float16),
                                out_mask=feats["out_mask"].copy(),
                                phase_feats=feats["phase_feats"].astype(np.float16),
                                anchor=feats["anchor"].astype(np.float32),
                                action=action,
                                phys_action=phys_action,
                                local_stats=local_stats,
                                nbr_stats=_neighbor_stats(last_local_stats, nbrs_of.get(iid, ())),
                                is_switch=bool(action != cur_pos),
                            )

                for iid in bg_due:
                    geom = geoms[iid]
                    fsm = fsms[iid]
                    obs = _build_phase_observations(
                        geom,
                        lw,
                        lane_near,
                        lane_eta,
                        lane_close,
                        lane_all,
                        step,
                        fsm.phase,
                        last_served[iid],
                        float(fsm.green_elapsed_seconds),
                    )
                    chosen = bg_controller.select_phase(obs, fsm.phase)  # type: ignore[union-attr]
                    bg_switched = fsm.request_switch(chosen)
                    if bg_switched:
                        eng.set_tl_phase(iid, geom.spec.yellow_phase_id)
                    if collect:
                        q_rel, near_rel, o_max = _node_moment(geom, lw, lane_count, lane_near)
                        last_local_stats[iid] = np.array(
                            [
                                q_rel,
                                near_rel,
                                o_max,
                                1.0 if bg_switched else 0.0,
                                protocol.interval / 30.0,
                                fsm.green_elapsed_seconds / 60.0,
                            ],
                            dtype=np.float32,
                        )

            eng.next_step()
            if eval_p95:
                all_v = set(str(v) for v in eng.get_vehicles(include_waiting=True))
                for v in all_v - active_vehicles:
                    arrivals[v] = step + 1
                for v in active_vehicles - all_v:
                    if v in arrivals:
                        trip_times.append(float(step + 1 - arrivals[v]))
                active_vehicles = all_v

            for iid in inter_ids:
                if fsms[iid].tick():
                    last_served[iid][fsms[iid].phase] = float(step + 1)
                    eng.set_tl_phase(iid, geoms[iid].spec.green_phases[fsms[iid].phase].phase_id)

        trajectories: dict[str, NodeTrajectory] = {}
        if collect:
            for iid in rl_ids:
                if iid not in geoms:
                    continue
                if pending[iid] is not None:
                    pending[iid].reward = take_interval_reward(iid, n_steps)
                    pending[iid].next_targets = np.zeros(3, dtype=np.float32)
                    records[iid].append(pending[iid])
                recs = records[iid]
                if not recs:
                    continue
                trajectories[iid] = _stack_records(geoms[iid], iid, protocol, recs)

        n_all = len(eng.get_vehicles(include_waiting=True))
        n_active = len(eng.get_vehicles(include_waiting=False))
        total_switches = float(sum(f.total_switches for f in fsms.values()))
        n_nodes_f = float(len(inter_ids))
        sw_per_node = total_switches / max(1.0, n_nodes_f)
        sw_per_node_min = sw_per_node / max(1e-6, n_steps / 60.0)
        t_green_mean = (
            float(n_steps)
            if sw_per_node <= 1e-6
            else max(0.0, (n_steps / sw_per_node) - float(protocol.yellow))
        )
        metrics: dict[str, float] = {
            "cf_att": float(eng.get_average_travel_time()),
            "aql_per_inter": float(np.mean(q_samples)) if q_samples else 0.0,
            "spw": float(n_all - n_active),
            "in_network": float(n_active),
            "switches": total_switches,
            "n_nodes": n_nodes_f,
            "sw_per_node_min": float(sw_per_node_min),
            "t_green_mean": float(t_green_mean),
        }
        if eval_p95:
            n_completed = len(trip_times)
            for v in active_vehicles:
                if v in arrivals:
                    trip_times.append(float(n_steps - arrivals[v]))
            metrics["completed_trips"] = float(n_completed)
            metrics["p95_trip"] = float(np.percentile(trip_times, 95)) if trip_times else 0.0
            metrics["mean_trip"] = float(np.mean(trip_times)) if trip_times else 0.0
        if audit_reward and reward_nodes:
            metrics["disc_flow"] = float(np.mean([ep_flow[i] for i in reward_nodes]))
            metrics["disc_delay"] = float(np.mean([ep_delay[i] for i in reward_nodes]))
        per_node_aql = {iid: (node_q[iid] / max(1, n_samples)) for iid in inter_ids}
        return RolloutOutput(trajectories=trajectories, metrics=metrics, per_node_aql=per_node_aql)
    finally:
        if cfg_path and os.path.exists(cfg_path):
            os.remove(cfg_path)


def _stack_records(
    geom: NodeGeometry, iid: str, protocol: Protocol, recs: list[_Pending]
) -> NodeTrajectory:
    return NodeTrajectory(
        iid=iid,
        protocol=protocol.name,
        in_feats=np.stack([r.in_feats for r in recs]).astype(np.float16),
        in_mask=np.stack([r.in_mask for r in recs]),
        out_feats=np.stack([r.out_feats for r in recs]).astype(np.float16),
        out_mask=np.stack([r.out_mask for r in recs]),
        phase_feats=np.stack([r.phase_feats for r in recs]).astype(np.float16),
        anchor=np.stack([r.anchor for r in recs]).astype(np.float32),
        relations=geom.relations,
        actions=np.array([r.action for r in recs], dtype=np.int64),
        phys_actions=np.array([r.phys_action for r in recs], dtype=np.int64),
        rewards=np.array([r.reward for r in recs], dtype=np.float32),
        local_stats=np.stack([r.local_stats for r in recs]).astype(np.float32),
        nbr_stats=np.stack([r.nbr_stats for r in recs]).astype(np.float32),
        next_targets=np.stack([r.next_targets for r in recs]).astype(np.float32),
        dt=float(protocol.interval),
    )
