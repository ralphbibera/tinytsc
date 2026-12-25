"""Public drop-in API for TinyTSC-Kinematic (numpy-only, zero communication).

Use in any CityFlow benchmark in 5 lines::

    from tinytsc import CityFlowTinyTSC

    ctrl = CityFlowTinyTSC.from_roadnet("roadnet_4_4.json", protocol="fast")
    for step in range(3600):
        ctrl.step(eng, step)
        eng.next_step()

Or use the simulator-agnostic scorer directly (SUMO, LibSignal, custom envs)::

    from tinytsc import load_champion

    scorer = load_champion("fast")   # 22 scalars, ~20 us/decision
    phase_idx = scorer.select(local_kin_obs)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

from tinytsc.features import extract_intersection_features
from tinytsc.fsm import SignalFSM
from tinytsc.kinematic import KinematicScorer
from tinytsc.rollout import PROTOCOLS, Protocol
from tinytsc.runner import parse_roadnet
from tinytsc.types import IntersectionSpec, SignalConfig


def load_champion_weights(path: str | Path | None = None) -> dict[str, Any]:
    """Load the bundled 44-parameter TinyTSC-Kinematic champion JSON (or a custom file)."""
    if path is not None:
        return dict(json.loads(Path(path).read_text(encoding="utf-8")))
    data_file = resources.files("tinytsc").joinpath("weights/champion.json")
    return dict(json.loads(data_file.read_text(encoding="utf-8")))


def load_champion_params(
    protocol: str = "fast", path: str | Path | None = None
) -> dict[str, float]:
    """Return the scalar weights for ``protocol`` ('fast' or 'native').

    Both protocols carry 22 CMA-ES-learned weights; ``fast`` (v3) also includes
    the fixed structural constant ``age_cap = 3.0`` (23 numeric entries).
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol!r}; expected one of {tuple(PROTOCOLS)}")
    doc = load_champion_weights(path)
    if protocol in doc and isinstance(doc[protocol], Mapping):
        block: Mapping[str, Any] = doc[protocol]
    elif "best" in doc and isinstance(doc["best"], Mapping) and "params" in doc["best"]:
        block = doc["best"]["params"]
    elif all(isinstance(v, (int, float)) for v in doc.values()):
        block = doc
    else:
        raise ValueError(
            f"Weights file does not contain a '{protocol}' block or flat numeric mapping"
        )
    if isinstance(block, Mapping) and "best" in block and "params" in block["best"]:
        block = block["best"]["params"]
    return {str(k): float(v) for k, v in block.items()}


def load_champion(protocol: str = "fast", path: str | Path | None = None) -> KinematicScorer:
    """Load a simulator-agnostic ``KinematicScorer`` for ``protocol`` ('fast' or 'native')."""
    return KinematicScorer(load_champion_params(protocol, path=path))


class CityFlowTinyTSC:
    """Drop-in decentralized CityFlow controller with formally verified SignalFSM timing.

    Works on all intersections or any subset (pass ``intersection_ids`` for
    partial-deployment benchmarks alongside FixedTime or MaxPressure neighbors).
    """

    def __init__(
        self,
        specs: Sequence[IntersectionSpec],
        road_len: Mapping[str, float],
        *,
        protocol: str | Protocol = "fast",
        params: Mapping[str, float] | None = None,
        intersection_ids: Sequence[str] | None = None,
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
        self.road_len = dict(road_len)

        allow = set(intersection_ids) if intersection_ids is not None else None
        self.specs: dict[str, IntersectionSpec] = {}
        for spec in specs:
            if allow is not None and spec.intersection_id not in allow:
                continue
            if self.protocol.max_phases is not None:
                spec = replace(spec, green_phases=spec.green_phases[: self.protocol.max_phases])
            self.specs[spec.intersection_id] = spec
        if allow is not None:
            missing = allow - set(self.specs)
            if missing:
                raise ValueError(f"Unknown intersection_ids not in roadnet: {sorted(missing)}")

        self.fsms: dict[str, SignalFSM] = {}
        self._last_served: dict[str, list[float]] = {}
        self._prev_q: dict[str, dict[str, float]] = {}
        self._prev_occ: dict[str, dict[str, float]] = {}
        self._phases_pushed = False
        self._stepped = False
        self._init_state()

    @classmethod
    def from_roadnet(
        cls,
        roadnet_path: str | Path,
        *,
        protocol: str | Protocol = "fast",
        params: Mapping[str, float] | None = None,
        intersection_ids: Sequence[str] | None = None,
        weights_path: str | Path | None = None,
    ) -> CityFlowTinyTSC:
        """Build a controller directly from a CityFlow roadnet JSON file."""
        specs, road_len = parse_roadnet(roadnet_path)
        return cls(
            specs,
            road_len,
            protocol=protocol,
            params=params,
            intersection_ids=intersection_ids,
            weights_path=weights_path,
        )

    def _init_state(self) -> None:
        self.fsms.clear()
        self._last_served.clear()
        self._prev_q.clear()
        self._prev_occ.clear()
        for iid, spec in self.specs.items():
            n_phases = len(spec.green_phases)
            self.fsms[iid] = SignalFSM(
                SignalConfig(
                    num_phases=n_phases,
                    min_green_seconds=self.protocol.min_green,
                    decision_interval_seconds=self.protocol.interval,
                    yellow_seconds=self.protocol.yellow,
                    max_green_seconds=None,
                )
            )
            self._last_served[iid] = [0.0] * n_phases
            self._prev_q[iid] = {}
            self._prev_occ[iid] = {}
        self._phases_pushed = False
        self._stepped = False

    def reset(self, eng: Any | None = None) -> None:
        """Reset FSM timers and detector history for a new episode."""
        self._init_state()
        if eng is not None:
            for iid, spec in self.specs.items():
                eng.set_tl_phase(iid, spec.green_phases[0].phase_id)
            self._phases_pushed = True

    def step(self, eng: Any, step: int) -> None:
        """Call once per simulation second immediately BEFORE ``eng.next_step()``.

        Handles initial phase setup on the first call, advances the verified
        ``SignalFSM`` for the 1 s that just elapsed (preserving exact 5 s yellow
        clearance and min-green invariants), runs the local 22-scalar scorer on
        due intersections, and applies phase changes via ``eng.set_tl_phase``.
        """
        if not self._phases_pushed:
            for iid, spec in self.specs.items():
                eng.set_tl_phase(iid, spec.green_phases[0].phase_id)
            self._phases_pushed = True
        elif self._stepped:
            for iid, fsm in self.fsms.items():
                if fsm.tick():
                    self._last_served[iid][fsm.phase] = float(step)
                    eng.set_tl_phase(iid, self.specs[iid].green_phases[fsm.phase].phase_id)

        due = [iid for iid, fsm in self.fsms.items() if fsm.is_decision_due()]
        if due:
            snap_state = (
                eng.get_lane_waiting_vehicle_count(),
                eng.get_lane_vehicles(),
                eng.get_vehicle_distance(),
                eng.get_vehicle_speed(),
            )
            tick_cache: dict[str, dict[str, Any]] = {}
            for iid in due:
                spec = self.specs[iid]
                fsm = self.fsms[iid]
                self._last_served[iid][fsm.phase] = float(step)
                feats = extract_intersection_features(
                    eng,
                    spec,
                    self.road_len,
                    cur_phase_pos=fsm.phase,
                    step=step,
                    last_served=self._last_served[iid],
                    green_elapsed=fsm.green_elapsed_seconds,
                    prev_q=self._prev_q[iid],
                    prev_occ=self._prev_occ[iid],
                    decision_interval=self.protocol.interval,
                    min_green=self.protocol.min_green,
                    yellow=self.protocol.yellow,
                    snap_state=snap_state,
                    lane_cache=tick_cache,
                )
                self._prev_q[iid] = feats["lane_q"]
                self._prev_occ[iid] = feats["lane_occ"]
                action = self.scorer.select(feats["kin"])
                if fsm.request_switch(action):
                    eng.set_tl_phase(iid, spec.yellow_phase_id)
        self._stepped = True

    @property
    def total_switches(self) -> int:
        return sum(fsm.total_switches for fsm in self.fsms.values())

    @property
    def per_intersection_switches(self) -> dict[str, int]:
        return {iid: fsm.total_switches for iid, fsm in self.fsms.items()}
