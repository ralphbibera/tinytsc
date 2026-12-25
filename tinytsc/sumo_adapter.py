"""Zero-shot SUMO / RESCO adapter for TinyTSC-Kinematic and literature baselines.

Maps local TraCI lane observations directly into the exact same ``kin`` feature
dictionary and formally verified ``SignalFSM`` used in CityFlow — enabling true
cross-simulator zero-shot transfer (CityFlow -> SUMO) with zero retraining.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.api import load_champion_params
from tinytsc.baselines import EfficientAdvMPPolicy, EfficientMPPolicy
from tinytsc.fsm import SignalFSM
from tinytsc.kinematic import KINEMATIC_ADVMP, KinematicScorer
from tinytsc.rollout import PROTOCOLS, Protocol
from tinytsc.types import SignalConfig

OBS_LENGTH_M = 167.0
FAR_LENGTH_M = 330.0
VEH_SLOT_M = 7.5


@dataclass(frozen=True)
class SumoPhaseSpec:
    state: str
    in_lanes: tuple[str, ...]
    out_lanes: tuple[str, ...]
    scale: float


@dataclass
class SumoTLSState:
    tls_id: str
    phases: tuple[SumoPhaseSpec, ...]
    fsm: SignalFSM
    last_served: list[float]
    prev_q: dict[str, float]
    yellow_state: str = ""


def _make_yellow_state(prev_state: str, next_state: str) -> str:
    out: list[str] = []
    for a, b in zip(prev_state, next_state):
        if a in ("G", "g") and b not in ("G", "g"):
            out.append("y")
        else:
            out.append(a)
    return "".join(out)


def parse_sumo_tls(
    traci: Any,
    tls_id: str,
    *,
    min_green: int = 10,
    decision_interval: int = 2,
    yellow: int = 5,
    max_phases: int | None = None,
    fixed_green_seconds: int | None = None,
) -> SumoTLSState | None:
    """Extract deduplicated green phases and lane mappings for a SUMO traffic light."""
    logics = traci.trafficlight.getAllProgramLogics(tls_id)
    if not logics:
        return None
    logic = logics[0]
    links = traci.trafficlight.getControlledLinks(tls_id)
    seen_states: set[str] = set()
    phases: list[SumoPhaseSpec] = []

    for ph in logic.phases:
        st = str(ph.state)
        if "y" in st or "Y" in st:
            continue
        if "G" not in st and "g" not in st:
            continue
        if st in seen_states:
            continue
        seen_states.add(st)

        # Prefer protected 'G' movements when present; fall back to 'g'
        active_chars = ("G",) if "G" in st else ("g",)
        in_l: list[str] = []
        out_l: list[str] = []
        for idx, ch in enumerate(st):
            if ch not in active_chars or idx >= len(links):
                continue
            for link_tuple in links[idx]:
                if len(link_tuple) >= 2:
                    inc, outc = str(link_tuple[0]), str(link_tuple[1])
                    if inc not in in_l:
                        in_l.append(inc)
                    if outc not in out_l:
                        out_l.append(outc)
        if not in_l:
            continue
        scale = float(len(in_l)) / max(1.0, float(len(out_l)))
        phases.append(
            SumoPhaseSpec(state=st, in_lanes=tuple(in_l), out_lanes=tuple(out_l), scale=scale)
        )
        if max_phases is not None and len(phases) >= max_phases:
            break

    if len(phases) < 2:
        return None

    fsm = SignalFSM(
        SignalConfig(
            num_phases=len(phases),
            min_green_seconds=fixed_green_seconds if fixed_green_seconds is not None else min_green,
            decision_interval_seconds=decision_interval,
            yellow_seconds=yellow,
            max_green_seconds=fixed_green_seconds,
        )
    )
    return SumoTLSState(
        tls_id=tls_id,
        phases=tuple(phases),
        fsm=fsm,
        last_served=[0.0] * len(phases),
        prev_q={},
    )


def extract_sumo_kin(
    traci: Any,
    tls: SumoTLSState,
    step: int,
    lane_len_cache: dict[str, float],
    lane_vmax_cache: dict[str, float],
    tick_snap_cache: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, float]]:
    """Build the exact local ``kin`` dict for one SUMO intersection via TraCI."""
    n_phases = len(tls.phases)
    max_in = max(len(p.in_lanes) for p in tls.phases)
    max_out = max(1, max(len(p.out_lanes) for p in tls.phases))

    in_q = np.zeros((n_phases, max_in), dtype=np.float32)
    in_bands = np.zeros((n_phases, max_in, 4), dtype=np.float32)
    in_speed = np.zeros((n_phases, max_in), dtype=np.float32)
    in_dq = np.zeros((n_phases, max_in), dtype=np.float32)
    in_mask = np.zeros((n_phases, max_in), dtype=bool)

    out_q = np.zeros((n_phases, max_out), dtype=np.float32)
    out_n = np.zeros((n_phases, max_out), dtype=np.float32)
    out_cap = np.ones((n_phases, max_out), dtype=np.float32)
    out_speed = np.zeros((n_phases, max_out), dtype=np.float32)
    out_mask = np.zeros((n_phases, max_out), dtype=bool)
    age = np.zeros(n_phases, dtype=np.float32)
    scale = np.zeros(n_phases, dtype=np.float32)
    new_prev_q: dict[str, float] = {}

    def _snap(lane: str) -> dict[str, Any]:
        if lane in tick_snap_cache:
            return tick_snap_cache[lane]
        if lane not in lane_len_cache:
            lane_len_cache[lane] = max(10.0, float(traci.lane.getLength(lane)))
            lane_vmax_cache[lane] = max(1.0, float(traci.lane.getMaxSpeed(lane)))
        llen = lane_len_cache[lane]
        vmax = lane_vmax_cache[lane]
        vehs = traci.lane.getLastStepVehicleIDs(lane)
        n_veh = len(vehs)
        q = 0.0
        spd_sum = 0.0
        b0 = b1 = b2 = b3 = 0
        for v in vehs:
            sp = float(traci.vehicle.getSpeed(v))
            spd_sum += sp
            if sp < 0.1:
                q += 1.0
            else:
                d = llen - float(traci.vehicle.getLanePosition(v))
                if 0.0 <= d <= FAR_LENGTH_M:
                    if d <= 45.0:
                        b0 += 1
                    elif d <= 100.0:
                        b1 += 1
                    elif d <= OBS_LENGTH_M:
                        b2 += 1
                    else:
                        b3 += 1
        snap = {
            "q": q,
            "n": float(n_veh),
            "cap": max(1.0, llen / VEH_SLOT_M),
            "mean_speed_norm": min(1.0, (spd_sum / n_veh) / vmax) if n_veh else 0.0,
            "bands": (b0, b1, b2, b3),
        }
        tick_snap_cache[lane] = snap
        return snap

    for p_pos, pspec in enumerate(tls.phases):
        scale[p_pos] = pspec.scale
        age[p_pos] = float(step - tls.last_served[p_pos])
        for li, lane in enumerate(pspec.in_lanes):
            s = _snap(lane)
            in_mask[p_pos, li] = True
            in_q[p_pos, li] = s["q"]
            in_bands[p_pos, li] = s["bands"]
            in_speed[p_pos, li] = s["mean_speed_norm"]
            in_dq[p_pos, li] = float(np.clip(s["q"] - tls.prev_q.get(lane, s["q"]), -10.0, 10.0))
            new_prev_q[lane] = s["q"]
        for li, lane in enumerate(pspec.out_lanes):
            s = _snap(lane)
            out_mask[p_pos, li] = True
            out_q[p_pos, li] = s["q"]
            out_n[p_pos, li] = s["n"]
            out_cap[p_pos, li] = s["cap"]
            out_speed[p_pos, li] = s["mean_speed_norm"]

    kin = {
        "in_q": in_q,
        "in_bands": in_bands,
        "in_speed": in_speed,
        "in_dq": in_dq,
        "in_mask": in_mask,
        "out_q": out_q,
        "out_n": out_n,
        "out_cap": out_cap,
        "out_speed": out_speed,
        "out_mask": out_mask,
        "age": age,
        "scale": scale,
        "cur": int(tls.fsm.phase),
        "green_elapsed": float(tls.fsm.green_elapsed_seconds),
        "min_green": float(tls.fsm.config.min_green_seconds),
    }
    return kin, new_prev_q


class SumoTinyTSC:
    """Drop-in decentralized SUMO / TraCI controller with verified SignalFSM timing.

    Use inside any existing TraCI, RESCO, or ``sumo-rl`` loop (1 s step length)::

        from tinytsc import SumoTinyTSC

        ctrl = SumoTinyTSC(protocol="fast")
        ctrl.attach(traci)  # call once after traci.start(...)
        for step in range(3600):
            ctrl.step(traci, step)
            traci.simulationStep()
    """

    def __init__(
        self,
        *,
        protocol: str | Protocol = "fast",
        params: Mapping[str, float] | None = None,
        tls_ids: Sequence[str] | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        if isinstance(protocol, str):
            if protocol not in PROTOCOLS:
                raise ValueError(
                    f"Unknown protocol {protocol!r}; expected one of {tuple(PROTOCOLS)}"
                )
            self.protocol = PROTOCOLS[protocol]
        else:
            self.protocol = protocol
        self.params = (
            dict(params)
            if params is not None
            else load_champion_params(self.protocol.name, path=weights_path)
        )
        self.scorer = KinematicScorer(self.params)
        self._requested_tls_ids = tuple(tls_ids) if tls_ids is not None else None
        self.tls_map: dict[str, SumoTLSState] = {}
        self._lane_len_cache: dict[str, float] = {}
        self._lane_vmax_cache: dict[str, float] = {}
        self._attached = False
        self._stepped = False

    def attach(self, traci: Any) -> None:
        """Bind to an active TraCI session and push initial green phases."""
        self.tls_map.clear()
        self._lane_len_cache.clear()
        self._lane_vmax_cache.clear()
        available = list(traci.trafficlight.getIDList())
        if self._requested_tls_ids is not None:
            missing = set(self._requested_tls_ids) - set(available)
            if missing:
                raise ValueError(f"Unknown SUMO tls_ids not in network: {sorted(missing)}")
            target_ids = list(self._requested_tls_ids)
        else:
            target_ids = available

        for tid in target_ids:
            st = parse_sumo_tls(
                traci,
                str(tid),
                min_green=self.protocol.min_green,
                decision_interval=self.protocol.interval,
                yellow=self.protocol.yellow,
                max_phases=self.protocol.max_phases,
                fixed_green_seconds=None,
            )
            if st is not None:
                self.tls_map[str(tid)] = st
                traci.trafficlight.setRedYellowGreenState(str(tid), st.phases[0].state)
        self._attached = True
        self._stepped = False

    def reset(self, traci: Any | None = None) -> None:
        """Reset state for a new SUMO episode (pass ``traci`` to re-attach immediately)."""
        self.tls_map.clear()
        self._lane_len_cache.clear()
        self._lane_vmax_cache.clear()
        self._attached = False
        self._stepped = False
        if traci is not None:
            self.attach(traci)

    def step(self, traci: Any, step: int) -> None:
        """Call once per 1-second simulation tick immediately BEFORE ``traci.simulationStep()``."""
        if not self._attached:
            self.attach(traci)
        elif self._stepped:
            for tid, tls in self.tls_map.items():
                if tls.fsm.tick():
                    tls.last_served[tls.fsm.phase] = float(step)
                    traci.trafficlight.setRedYellowGreenState(tid, tls.phases[tls.fsm.phase].state)

        due = [tid for tid, tls in self.tls_map.items() if tls.fsm.is_decision_due()]
        if due:
            tick_cache: dict[str, dict[str, Any]] = {}
            for tid in due:
                tls = self.tls_map[tid]
                tls.last_served[tls.fsm.phase] = float(step)
                kin, new_q = extract_sumo_kin(
                    traci, tls, step, self._lane_len_cache, self._lane_vmax_cache, tick_cache
                )
                tls.prev_q = new_q
                action = int(self.scorer.select(kin))
                prev_state = tls.phases[tls.fsm.phase].state
                if tls.fsm.request_switch(action):
                    yst = _make_yellow_state(prev_state, tls.phases[action].state)
                    tls.yellow_state = yst
                    traci.trafficlight.setRedYellowGreenState(tid, yst)
        self._stepped = True

    @property
    def total_switches(self) -> int:
        return sum(tls.fsm.total_switches for tls in self.tls_map.values())

    @property
    def per_intersection_switches(self) -> dict[str, int]:
        return {tid: tls.fsm.total_switches for tid, tls in self.tls_map.items()}


def run_sumo_episode(
    sumocfg_path: str,
    controller: str,
    *,
    protocol: str = "fast",
    sim_seconds: int = 3600,
    step_length: float = 1.0,
    seed: int = 0,
    weights_path: str | None = None,
    sumo_binary: str = "sumo",
) -> dict[str, float]:
    """Run one headless SUMO episode with ``SignalFSM`` and return travel-time metrics.

    Supported ``controller`` values:
      ``fixed30``, ``max_pressure``, ``efficient_mp``, ``adv_mp``, ``adv_mp_mean``, ``tinytsc``.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol!r}; expected one of {tuple(PROTOCOLS)}")
    if abs(float(step_length) - 1.0) > 1e-9:
        raise ValueError(
            f"SignalFSM ticks in 1-second steps; step_length must be 1.0 (got {step_length})"
        )

    proto = PROTOCOLS[protocol]
    min_green = proto.min_green
    interval = proto.interval
    yellow = proto.yellow
    max_phases = proto.max_phases
    is_fixed = controller == "fixed30"

    scorer: Any = None
    if controller == "tinytsc":
        scorer = KinematicScorer(load_champion_params(protocol, path=weights_path))
    elif controller == "adv_mp":
        scorer = KinematicScorer(KINEMATIC_ADVMP)
    elif controller == "max_pressure":
        mp_params = {
            **KINEMATIC_ADVMP,
            "w_hold_0": 0.0,
            "w_hold_1": 0.0,
            "w_hold_2": 0.0,
            "w_sw_0": 0.0,
            "w_sw_1": 0.0,
            "w_sw_2": 0.0,
        }
        scorer = KinematicScorer(mp_params)
    elif controller == "efficient_mp":
        scorer = EfficientMPPolicy()
    elif controller == "adv_mp_mean":
        scorer = EfficientAdvMPPolicy()
    elif controller != "fixed30":
        raise ValueError(f"Unknown SUMO controller {controller!r}")

    import traci

    sumo_cmd = [
        sumo_binary,
        "-c",
        str(sumocfg_path),
        "--no-warnings",
        "true",
        "--no-step-log",
        "true",
        "--seed",
        str(int(seed)),
        "--time-to-teleport",
        "-1",
        "--step-length",
        "1.0",
    ]
    traci.start(sumo_cmd)
    try:
        tls_map: dict[str, SumoTLSState] = {}
        for tid in traci.trafficlight.getIDList():
            st = parse_sumo_tls(
                traci,
                tid,
                min_green=min_green,
                decision_interval=interval,
                yellow=yellow,
                max_phases=max_phases,
                fixed_green_seconds=30 if is_fixed else None,
            )
            if st is not None:
                tls_map[tid] = st
                traci.trafficlight.setRedYellowGreenState(tid, st.phases[0].state)

        lane_len_cache: dict[str, float] = {}
        lane_vmax_cache: dict[str, float] = {}
        depart_time: dict[str, float] = {}
        completed_durations: list[float] = []
        total_wait_samples: list[float] = []
        n_steps = int(sim_seconds)

        for step in range(n_steps):
            if step > 0:
                for tid, tls in tls_map.items():
                    if tls.fsm.tick():
                        tls.last_served[tls.fsm.phase] = float(step)
                        traci.trafficlight.setRedYellowGreenState(
                            tid, tls.phases[tls.fsm.phase].state
                        )

            due = [
                tid
                for tid, tls in tls_map.items()
                if tls.fsm.is_decision_due() or tls.fsm.is_max_green_reached()
            ]
            if due:
                tick_cache: dict[str, dict[str, Any]] = {}
                for tid in due:
                    tls = tls_map[tid]
                    tls.last_served[tls.fsm.phase] = float(step)
                    if is_fixed:
                        action = (tls.fsm.phase + 1) % len(tls.phases)
                    else:
                        kin, new_q = extract_sumo_kin(
                            traci, tls, step, lane_len_cache, lane_vmax_cache, tick_cache
                        )
                        tls.prev_q = new_q
                        action = int(scorer.select(kin))
                    prev_state = tls.phases[tls.fsm.phase].state
                    if tls.fsm.request_switch(action):
                        yst = _make_yellow_state(prev_state, tls.phases[action].state)
                        tls.yellow_state = yst
                        traci.trafficlight.setRedYellowGreenState(tid, yst)

            traci.simulationStep()
            sim_t = float(traci.simulation.getTime())
            for vid in traci.simulation.getDepartedIDList():
                depart_time[str(vid)] = sim_t
            for vid in traci.simulation.getArrivedIDList():
                v = str(vid)
                if v in depart_time:
                    completed_durations.append(sim_t - depart_time.pop(v))

            if step % 30 == 0:
                q_tot = 0.0
                for tls in tls_map.values():
                    seen_in = {l for p in tls.phases for l in p.in_lanes}
                    q_tot += sum(float(traci.lane.getLastStepHaltingNumber(l)) for l in seen_in)
                total_wait_samples.append(q_tot / max(1, len(tls_map)))

            if traci.simulation.getMinExpectedNumber() <= 0 and step > 60:
                break

        # Include still-running vehicles' elapsed time (matches CityFlow's ATT definition)
        final_t = float(traci.simulation.getTime())
        all_durations = list(completed_durations) + [
            max(0.0, final_t - t0) for t0 in depart_time.values()
        ]
        total_sw = float(sum(t.fsm.total_switches for t in tls_map.values()))
        return {
            "att": float(np.mean(all_durations)) if all_durations else 0.0,
            "completed_att": float(np.mean(completed_durations)) if completed_durations else 0.0,
            "p95_trip": float(np.percentile(all_durations, 95)) if all_durations else 0.0,
            "aql_per_inter": float(np.mean(total_wait_samples)) if total_wait_samples else 0.0,
            "completed": float(len(completed_durations)),
            "in_network": float(len(depart_time)),
            "switches": total_sw,
            "n_nodes": float(len(tls_map)),
            "sim_end_s": final_t,
        }
    finally:
        traci.close()
