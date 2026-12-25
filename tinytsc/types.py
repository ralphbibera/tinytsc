"""Strictly typed domain structures for TinyTSC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypedDict

SignalMode = Literal["GREEN", "YELLOW"]


class KinematicObs(TypedDict, total=False):
    """Local per-intersection observation dict accepted by ``KinematicScorer``.

    All arrays are indexed by phase ``p in [0, P)`` and padded lane slot
    ``l in [0, L_in)`` or ``m in [0, L_out)``, with boolean masks marking valid
    slots. Distance bands partition moving vehicles (speed >= 0.1 m/s) upstream
    of the stop bar into ``[0-45, 45-100, 100-167, 167-330]`` meters.

    Required keys:
      - ``in_q``: float array ``[P, L_in]`` — waiting vehicles (speed < 0.1 m/s)
      - ``in_bands``: float array ``[P, L_in, 4]`` — moving vehicles in 4 distance bands
      - ``in_mask``: bool array ``[P, L_in]`` — valid incoming lane mask
      - ``out_q``: float array ``[P, L_out]`` — waiting vehicles on outgoing lanes
      - ``out_n``: float array ``[P, L_out]`` — total vehicles on outgoing lanes
      - ``out_cap``: float array ``[P, L_out]`` — lane vehicle capacity (``lane_len / 7.5``)
      - ``out_speed``: float array ``[P, L_out]`` — normalized mean speed ``mean_v / v_max in [0, 1]``
      - ``out_mask``: bool array ``[P, L_out]`` — valid outgoing lane mask
      - ``scale``: float array ``[P]`` — incoming/outgoing lane ratio ``n_in / max(1, n_out)``
      - ``age``: float array ``[P]`` — seconds elapsed since phase ``p`` was last served
      - ``cur``: int — index of the currently active green phase

    Optional keys (strongly recommended; bundled champion weights rely on them):
      - ``in_speed``: float array ``[P, L_in]`` — normalized mean speed ``mean_v / v_max in [0, 1]``
      - ``in_dq``: float array ``[P, L_in]`` — clipped queue delta since last tick ``in [-10, 10]``
      - ``green_elapsed``: float — seconds elapsed in the current green phase
      - ``min_green``: float — protocol minimum green duration in seconds
    """

    in_q: Any
    in_bands: Any
    in_mask: Any
    in_speed: Any
    in_dq: Any
    out_q: Any
    out_n: Any
    out_cap: Any
    out_speed: Any
    out_mask: Any
    scale: Any
    age: Any
    cur: int
    green_elapsed: float
    min_green: float


@dataclass(frozen=True)
class SignalConfig:
    """Per-intersection timing constraints (1:1 parity with src/types.ts)."""

    num_phases: int
    min_green_seconds: int
    decision_interval_seconds: int
    yellow_seconds: int = 5
    max_green_seconds: int | None = None

    def __post_init__(self) -> None:
        if self.num_phases < 1:
            raise ValueError(f"num_phases must be >= 1, got {self.num_phases}")
        if self.min_green_seconds < 1:
            raise ValueError(f"min_green_seconds must be >= 1, got {self.min_green_seconds}")
        if self.decision_interval_seconds < 1:
            raise ValueError(
                f"decision_interval_seconds must be >= 1, got {self.decision_interval_seconds}"
            )
        if self.yellow_seconds < 1:
            raise ValueError(f"yellow_seconds must be >= 1, got {self.yellow_seconds}")
        if self.max_green_seconds is not None and self.max_green_seconds < self.min_green_seconds:
            raise ValueError(
                f"max_green_seconds ({self.max_green_seconds}) < min_green_seconds ({self.min_green_seconds})"
            )


@dataclass(frozen=True)
class PhaseLaneMap:
    """Incoming/outgoing lane topology for a single green phase."""

    phase_id: int
    in_lanes: tuple[str, ...]
    out_lanes: tuple[str, ...]
    out_capacity_veh: float
    in_out_scale: float


@dataclass(frozen=True)
class IntersectionSpec:
    """Parsed static topology for a signalized intersection."""

    intersection_id: str
    yellow_phase_id: int
    green_phases: tuple[PhaseLaneMap, ...]
    all_in_lanes: tuple[str, ...]


@dataclass(frozen=True)
class PhaseObservation:
    """Snapshot of traffic features for one candidate green phase."""

    phase_pos: int
    in_waiting: float
    out_waiting: float
    near_running: float
    eta_weighted_running: float
    close_running: float
    out_total_veh: float
    out_occupancy: float
    is_current: bool
    age_seconds: float


@dataclass(frozen=True)
class EvalResult:
    """Standardized CityFlow evaluation metrics."""

    tag: str
    dataset: str
    cf_att: float
    aql_per_inter: float
    spw: int
    switches: int


class PhaseController(Protocol):
    """Interface implemented by all local signal controllers."""

    def select_phase(self, observations: tuple[PhaseObservation, ...], current_pos: int) -> int:
        """Return the selected green phase index in [0, len(observations))."""
        ...
