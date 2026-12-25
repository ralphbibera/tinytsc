"""Published literature baselines for apples-to-apples SignalFSM benchmarking.

All controllers share the exact same ``SignalFSM`` timing envelope and local
detector interface (zero communication):
  - FixedTime-30s: fixed-cycle 30 s per phase (municipal baseline)
  - SOTL: Self-Organizing Traffic Lights adaptation (Cools, Gershenson & D'Hooghe, 2007)
  - MaxPressure: classic queue-difference max-pressure (Varaiya, TRC 2013)
  - Efficient-MP: phase-level lane-mean pressure (Wu et al., arXiv:2112.02336)
  - Advanced-MP: sum-normalized queue + near-running - downstream waiting
    (Zhang et al., ICML 2022, arXiv:2112.10107)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tinytsc.types import PhaseObservation


@dataclass(frozen=True)
class BaselineMeta:
    key: str
    name: str
    citation: str
    venue: str
    arxiv: str
    params: int
    zero_shot: bool = True
    comms_free: bool = True


BASELINES_META: dict[str, BaselineMeta] = {
    "fixed30": BaselineMeta(
        key="fixed30",
        name="FixedTime-30s",
        citation="Municipal fixed-cycle baseline",
        venue="Standard",
        arxiv="",
        params=1,
    ),
    "sotl": BaselineMeta(
        key="sotl",
        name="SOTL",
        citation="Cools, Gershenson & D'Hooghe (2007)",
        venue="Self-Organization (Springer) / arXiv:nlin/0610040",
        arxiv="https://arxiv.org/abs/nlin/0610040",
        params=2,
    ),
    "max_pressure": BaselineMeta(
        key="max_pressure",
        name="MaxPressure",
        citation="Varaiya (2013)",
        venue="Transportation Research Part C, 36:177-195",
        arxiv="https://doi.org/10.1016/j.trc.2013.08.014",
        params=0,
    ),
    "efficient_mp": BaselineMeta(
        key="efficient_mp",
        name="Efficient-MP",
        citation="Wu, Zhang, Shen, Lü, Du & Wu (2021)",
        venue="arXiv:2112.02336 (Efficient Pressure)",
        arxiv="https://arxiv.org/abs/2112.02336",
        params=0,
    ),
    "adv_mp": BaselineMeta(
        key="adv_mp",
        name="Advanced-MP (Sum)",
        citation="Zhang, Wu, Shen, Lü, Du & Wu (2022)",
        venue="ICML 2022 (PMLR 162:26645-26654)",
        arxiv="https://arxiv.org/abs/2112.10107",
        params=0,
    ),
    "adv_mp_mean": BaselineMeta(
        key="adv_mp_mean",
        name="Advanced-MP (Lane-Mean)",
        citation="Zhang, Wu, Shen, Lü, Du & Wu (2022)",
        venue="ICML 2022 (Efficient Pressure + Effective Running)",
        arxiv="https://arxiv.org/abs/2112.10107",
        params=0,
    ),
    "tinytsc": BaselineMeta(
        key="tinytsc",
        name="TinyTSC-Kinematic",
        citation="TinyTSC (2026)",
        venue="Ours (TLA+ Verified SignalFSM)",
        arxiv="https://github.com/ralphbibera/tinytsc",
        params=22,
    ),
}


class MaxPressureController:
    """Classic MaxPressure (Varaiya 2013): argmax_p (in_waiting - out_waiting).

    Keeps ties on ``current_pos`` to match ``SignalFSM`` / SUMO parity.
    """

    def select_phase(self, observations: Sequence[PhaseObservation], current_pos: int) -> int:
        if not observations:
            return current_pos
        best_pos = current_pos
        cur_obs = next((o for o in observations if o.phase_pos == current_pos), None)
        best_score = (
            cur_obs.in_waiting - cur_obs.out_waiting if cur_obs is not None else float("-inf")
        )
        for obs in observations:
            if obs.phase_pos == current_pos:
                continue
            score = obs.in_waiting - obs.out_waiting
            if score > best_score:
                best_score = score
                best_pos = obs.phase_pos
        return best_pos


class SOTLController:
    """Threshold/gap-out SOTL adaptation (Cools, Gershenson & D'Hooghe, 2007).

    Instantaneous SignalFSM-tick adaptation: keeps green while the active phase
    has > ``mu`` waiting/close-running vehicles and competing red demand is
    below ``theta``; switches to the highest-demand competing phase once the
    active queue clears or competing demand crosses ``theta`` (never switches
    when competing demand is zero).
    """

    def __init__(self, theta: float = 12.0, mu: float = 2.0) -> None:
        self.theta = float(theta)
        self.mu = float(mu)

    def select_phase(self, observations: Sequence[PhaseObservation], current_pos: int) -> int:
        if len(observations) <= 1:
            return current_pos
        cur_obs = next((o for o in observations if o.phase_pos == current_pos), observations[0])
        others = [o for o in observations if o.phase_pos != current_pos]
        if not others:
            return current_pos
        best_other = max(
            others, key=lambda o: o.in_waiting + 0.5 * o.close_running + 0.05 * o.age_seconds
        )
        other_pressure = best_other.in_waiting + best_other.close_running
        if other_pressure <= 0.0:
            return current_pos
        cur_active = cur_obs.in_waiting + cur_obs.close_running
        if cur_active > self.mu and other_pressure < self.theta:
            return current_pos
        return best_other.phase_pos


class EfficientMPPolicy:
    """Efficient-MP (Wu et al., 2021): phase-level mean incoming minus mean outgoing queue.

    Uses the ``kin`` dict (``in_q``, ``in_mask``, ``out_q``, ``out_mask``, ``cur``)
    to normalize each phase by its exact incoming and outgoing lane counts,
    keeping ties on ``cur``.
    """

    def select(self, kin: Mapping[str, Any]) -> int:
        in_q = np.asarray(kin["in_q"], dtype=np.float64)
        in_m = np.asarray(kin["in_mask"], dtype=np.float64)
        out_q = np.asarray(kin["out_q"], dtype=np.float64)
        out_m = np.asarray(kin["out_mask"], dtype=np.float64)
        n_in = np.maximum(1.0, in_m.sum(axis=-1))
        n_out = np.maximum(1.0, out_m.sum(axis=-1))
        scores = (in_q * in_m).sum(axis=-1) / n_in - (out_q * out_m).sum(axis=-1) / n_out
        n_phases = int(scores.shape[0])
        if n_phases <= 1:
            return 0
        cur = int(kin.get("cur", 0))
        if not (0 <= cur < n_phases):
            return int(np.argmax(scores))
        others = [p for p in range(n_phases) if p != cur]
        best_other = others[int(np.argmax(scores[others]))]
        return int(best_other) if scores[best_other] > scores[cur] else cur

    def act_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, int]]:
        out: list[dict[str, int]] = []
        for r in requests:
            a = self.select(r["kin"])
            out.append({"iid": r["iid"], "action": a, "phys_action": a})
        return out


class EfficientAdvMPPolicy:
    """ICML-2022 Lane-Mean Advanced-MP (Zhang et al., arXiv:2112.10107).

    Combines Efficient Pressure (mean incoming minus mean outgoing waiting queue)
    with effective running vehicles within 167 m (bands 0..2), normalized per
    incoming lane:

        S(p) = sum_{l in in_p} (q_l + n_l(0-167m)) / |in_p| - sum_{m in out_p} q_m / |out_p|

    Keeps ties on ``cur`` for strict SignalFSM / SUMO parity.
    """

    def select(self, kin: Mapping[str, Any]) -> int:
        in_q = np.asarray(kin["in_q"], dtype=np.float64)
        in_bands = np.asarray(kin["in_bands"], dtype=np.float64)
        in_m = np.asarray(kin["in_mask"], dtype=np.float64)
        out_q = np.asarray(kin["out_q"], dtype=np.float64)
        out_m = np.asarray(kin["out_mask"], dtype=np.float64)
        near = in_bands[..., :3].sum(axis=-1)
        n_in = np.maximum(1.0, in_m.sum(axis=-1))
        n_out = np.maximum(1.0, out_m.sum(axis=-1))
        scores = ((in_q + near) * in_m).sum(axis=-1) / n_in - (out_q * out_m).sum(axis=-1) / n_out
        n_phases = int(scores.shape[0])
        if n_phases <= 1:
            return 0
        cur = int(kin.get("cur", 0))
        if not (0 <= cur < n_phases):
            return int(np.argmax(scores))
        others = [p for p in range(n_phases) if p != cur]
        best_other = others[int(np.argmax(scores[others]))]
        return int(best_other) if scores[best_other] > scores[cur] else cur

    def act_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, int]]:
        out: list[dict[str, int]] = []
        for r in requests:
            a = self.select(r["kin"])
            out.append({"iid": r["iid"], "action": a, "phys_action": a})
        return out
