"""Clean, testable traffic signal controllers (zero training dependencies)."""

from __future__ import annotations

from dataclasses import dataclass

from tinytsc.types import PhaseObservation


@dataclass(frozen=True)
class PhysicsParams:
    """Interpretable physics-anchor weights for raw ablation or ES tuning."""

    w_run: float = 1.0
    w_out: float = 1.0
    use_eta_running: bool = False
    use_out_total_density: bool = False
    w_out_total: float = 0.0
    w_stay: float = 0.0
    w_close_stay: float = 0.0
    occ_brake: float = 0.0
    occ_thresh: float = 0.70


class AdvMPController:
    """Sum-normalized Advanced MaxPressure baseline (Zhang et al., ICML 2022 variant).

    Scores each phase as ``in_waiting + near_running - scale * out_waiting``
    (where ``out_waiting`` in ``PhaseObservation`` is already scaled by
    ``|in_lanes| / max(1, |out_lanes|)``). Keeps ties on ``current_pos``.
    """

    def select_phase(self, observations: tuple[PhaseObservation, ...], current_pos: int) -> int:
        if not observations:
            return current_pos
        best_pos = current_pos
        cur_obs = next((o for o in observations if o.phase_pos == current_pos), None)
        best_score = (
            cur_obs.in_waiting + cur_obs.near_running - cur_obs.out_waiting
            if cur_obs is not None
            else float("-inf")
        )
        for obs in observations:
            if obs.phase_pos == current_pos:
                continue
            score = obs.in_waiting + obs.near_running - obs.out_waiting
            if score > best_score:
                best_score = score
                best_pos = obs.phase_pos
        return best_pos


class FixedTimeController:
    """Cycle through phases in order; the FSM max-green timer forces each switch."""

    def select_phase(self, observations: tuple[PhaseObservation, ...], current_pos: int) -> int:
        return (current_pos + 1) % len(observations)


class PhysicsController:
    """Modular physics controller for clean one-at-a-time ablations."""

    def __init__(self, params: PhysicsParams) -> None:
        self.params = params

    def score_phase(self, obs: PhaseObservation) -> float:
        p = self.params
        approaching = obs.eta_weighted_running if p.use_eta_running else obs.near_running
        downstream = (
            p.w_out_total * obs.out_total_veh
            if p.use_out_total_density
            else p.w_out * obs.out_waiting
        )
        excess_occ = max(0.0, obs.out_occupancy - p.occ_thresh)
        spill_pen = p.occ_brake * (excess_occ**2) * (obs.in_waiting + approaching)
        stay_bonus = (p.w_stay + p.w_close_stay * obs.close_running) if obs.is_current else 0.0
        return obs.in_waiting + p.w_run * approaching - downstream - spill_pen + stay_bonus

    def select_phase(self, observations: tuple[PhaseObservation, ...], current_pos: int) -> int:
        if not observations:
            return current_pos
        best_pos = current_pos
        cur_obs = next((o for o in observations if o.phase_pos == current_pos), None)
        best_score = self.score_phase(cur_obs) if cur_obs is not None else float("-inf")
        for obs in observations:
            if obs.phase_pos == current_pos:
                continue
            score = self.score_phase(obs)
            if score > best_score:
                best_score = score
                best_pos = obs.phase_pos
        return best_pos
