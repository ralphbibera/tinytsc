"""Unit tests for the SUMO/TraCI adapter and SumoTinyTSC drop-in controller."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from tinytsc import SumoTinyTSC
from tinytsc.sumo_adapter import extract_sumo_kin, parse_sumo_tls, run_sumo_episode


@dataclass
class _FakePhase:
    state: str


@dataclass
class _FakeLogic:
    phases: list[_FakePhase]


class _FakeTrafficLight:
    def __init__(self) -> None:
        self.states: dict[str, str] = {}
        self.history: list[tuple[str, str]] = []

    def getIDList(self) -> list[str]:
        return ["tls_0"]

    def getAllProgramLogics(self, _tls_id: str) -> list[_FakeLogic]:
        return [
            _FakeLogic(
                phases=[
                    _FakePhase("GGrr"),
                    _FakePhase("yyrr"),
                    _FakePhase("rrGG"),
                    _FakePhase("rryy"),
                ]
            )
        ]

    def getControlledLinks(self, _tls_id: str) -> list[list[tuple[str, str, str]]]:
        return [
            [("in_e", "out_w", "")],
            [("in_w", "out_e", "")],
            [("in_n", "out_s", "")],
            [("in_s", "out_n", "")],
        ]

    def setRedYellowGreenState(self, tls_id: str, state: str) -> None:
        self.states[tls_id] = state
        self.history.append((tls_id, state))


class _FakeLane:
    def __init__(self, vehs_by_lane: dict[str, list[str]]) -> None:
        self.vehs_by_lane = vehs_by_lane

    def getLength(self, _lane: str) -> float:
        return 200.0

    def getMaxSpeed(self, _lane: str) -> float:
        return 13.89

    def getLastStepVehicleIDs(self, lane: str) -> list[str]:
        return list(self.vehs_by_lane.get(lane, []))


class _FakeVehicle:
    def __init__(self, speeds: dict[str, float], pos: dict[str, float]) -> None:
        self.speeds = speeds
        self.pos = pos

    def getSpeed(self, vid: str) -> float:
        return self.speeds.get(vid, 0.0)

    def getLanePosition(self, vid: str) -> float:
        return self.pos.get(vid, 190.0)


class _FakeTraci:
    def __init__(
        self, vehs_by_lane: dict[str, list[str]], speeds: dict[str, float], pos: dict[str, float]
    ) -> None:
        self.trafficlight = _FakeTrafficLight()
        self.lane = _FakeLane(vehs_by_lane)
        self.vehicle = _FakeVehicle(speeds, pos)


def test_parse_and_extract_sumo_kin_and_dropin_timing():
    # Heavy queue waiting on N/S (phase 1), empty E/W (phase 0) -> should switch at step 10
    vehs = {"in_n": [f"v{i}" for i in range(6)], "in_s": [f"u{i}" for i in range(6)]}
    speeds = {v: 0.0 for lst in vehs.values() for v in lst}
    pos = {v: 185.0 for lst in vehs.values() for v in lst}
    traci = _FakeTraci(vehs, speeds, pos)

    tls = parse_sumo_tls(traci, "tls_0", min_green=10, decision_interval=2, yellow=5)
    assert tls is not None
    assert len(tls.phases) == 2

    kin, new_q = extract_sumo_kin(
        traci, tls, step=10, lane_len_cache={}, lane_vmax_cache={}, tick_snap_cache={}
    )
    assert kin["in_q"].shape == (2, 2)
    assert float(kin["in_q"][1].sum()) == 12.0
    assert new_q["in_n"] == 6.0

    ctrl = SumoTinyTSC(protocol="fast")
    ctrl.attach(traci)
    assert traci.trafficlight.states["tls_0"] == "GGrr"

    # Steps 0..9: min_green=10 must hold phase 0
    for step in range(10):
        ctrl.step(traci, step)
        assert traci.trafficlight.states["tls_0"] == "GGrr"
    # Step 10: decision due -> enters yellow ("yyrr")
    ctrl.step(traci, 10)
    assert traci.trafficlight.states["tls_0"] == "yyrr"
    assert ctrl.total_switches == 1
    # Steps 11..14: stays yellow for exact 5s clearance
    for step in range(11, 15):
        ctrl.step(traci, step)
        assert traci.trafficlight.states["tls_0"] == "yyrr"
    # Step 15: yellow finishes -> transitions into green phase 1 ("rrGG")
    ctrl.step(traci, 15)
    assert traci.trafficlight.states["tls_0"] == "rrGG"


def test_sumo_validation_guards():
    with pytest.raises(ValueError, match="Unknown protocol"):
        SumoTinyTSC(protocol="invalid")
    with pytest.raises(ValueError, match="Unknown protocol"):
        run_sumo_episode("dummy.sumocfg", "adv_mp", protocol="invalid")
    with pytest.raises(ValueError, match="step_length must be 1.0"):
        run_sumo_episode("dummy.sumocfg", "adv_mp", protocol="fast", step_length=0.5)
    with pytest.raises(ValueError, match="Unknown SUMO controller"):
        run_sumo_episode("dummy.sumocfg", "unknown_ctrl", protocol="fast")
