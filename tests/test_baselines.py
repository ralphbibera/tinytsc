"""Unit tests for published literature baselines (MaxPressure, SOTL, Efficient-MP)."""

from __future__ import annotations

import numpy as np

from tinytsc.baselines import (
    BASELINES_META,
    EfficientAdvMPPolicy,
    EfficientMPPolicy,
    MaxPressureController,
    SOTLController,
)
from tinytsc.types import PhaseObservation


def _obs(
    pos: int,
    in_w: float,
    out_w: float,
    near_r: float = 0.0,
    close_r: float = 0.0,
    age: float = 0.0,
    cur: bool = False,
) -> PhaseObservation:
    return PhaseObservation(
        phase_pos=pos,
        in_waiting=in_w,
        out_waiting=out_w,
        near_running=near_r,
        eta_weighted_running=0.0,
        close_running=close_r,
        out_total_veh=out_w,
        out_occupancy=0.1,
        is_current=cur,
        age_seconds=age,
    )


def test_max_pressure_ignores_running_vehicles():
    ctrl = MaxPressureController()
    obs = (
        _obs(0, in_w=5.0, out_w=2.0, near_r=10.0, cur=True),  # MP = 3
        _obs(1, in_w=6.0, out_w=1.0, near_r=0.0, cur=False),  # MP = 5
    )
    assert ctrl.select_phase(obs, 0) == 1


def test_sotl_holds_active_platoon_below_threshold_and_switches_above():
    ctrl = SOTLController(theta=10.0, mu=2.0)
    hold_obs = (
        _obs(0, in_w=4.0, out_w=0.0, close_r=1.0, cur=True),
        _obs(1, in_w=6.0, out_w=0.0, close_r=1.0, cur=False),
    )
    assert ctrl.select_phase(hold_obs, 0) == 0

    switch_obs = (
        _obs(0, in_w=4.0, out_w=0.0, close_r=1.0, cur=True),
        _obs(1, in_w=12.0, out_w=0.0, close_r=2.0, cur=False),
    )
    assert ctrl.select_phase(switch_obs, 0) == 1


def test_efficient_mp_uses_mean_per_lane_pressure():
    pol = EfficientMPPolicy()
    # Phase 0: 2 lanes with [4, 4] -> mean 4.0
    # Phase 1: 1 lane with [6] -> mean 6.0 (beats sum-MP where 8 > 6)
    kin = {
        "in_q": np.array([[4.0, 4.0], [6.0, 0.0]]),
        "in_mask": np.array([[True, True], [True, False]]),
        "out_q": np.zeros((2, 1)),
        "out_mask": np.ones((2, 1), dtype=bool),
    }
    assert pol.select(kin) == 1
    assert {"fixed30", "sotl", "max_pressure", "efficient_mp", "adv_mp", "tinytsc"} <= set(
        BASELINES_META
    )


def test_baselines_keep_ties_on_current_phase_and_never_thrash_empty():
    from tinytsc.controllers import AdvMPController

    empty = (
        _obs(0, in_w=0.0, out_w=0.0, cur=False),
        _obs(1, in_w=0.0, out_w=0.0, cur=True),
    )
    assert MaxPressureController().select_phase(empty, 1) == 1
    assert AdvMPController().select_phase(empty, 1) == 1
    assert SOTLController().select_phase(empty, 1) == 1

    kin_tie = {
        "in_q": np.zeros((2, 1)),
        "in_mask": np.ones((2, 1), dtype=bool),
        "out_q": np.zeros((2, 1)),
        "out_mask": np.ones((2, 1), dtype=bool),
        "cur": 1,
    }
    assert EfficientMPPolicy().select(kin_tie) == 1


def test_efficient_adv_mp_uses_lane_mean_and_effective_running():
    pol = EfficientAdvMPPolicy()
    # Phase 0: 2 lanes, q=[2,2], near=[2,2] -> mean (4+4)/2 = 4.0
    # Phase 1: 1 lane, q=[2], near=[4] (band 3 far=[10] ignored) -> mean 6.0
    kin = {
        "in_q": np.array([[2.0, 2.0], [2.0, 0.0]]),
        "in_bands": np.array(
            [
                [[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]],
                [[1.0, 2.0, 1.0, 10.0], [0.0, 0.0, 0.0, 0.0]],
            ]
        ),
        "in_mask": np.array([[True, True], [True, False]]),
        "out_q": np.zeros((2, 1)),
        "out_mask": np.ones((2, 1), dtype=bool),
        "cur": 0,
    }
    assert pol.select(kin) == 1
    assert "adv_mp_mean" in BASELINES_META
    # Keeps ties on cur
    kin_tie = {
        "in_q": np.zeros((2, 1)),
        "in_bands": np.zeros((2, 1, 4)),
        "in_mask": np.ones((2, 1), dtype=bool),
        "out_q": np.zeros((2, 1)),
        "out_mask": np.ones((2, 1), dtype=bool),
        "cur": 1,
    }
    assert pol.select(kin_tie) == 1
