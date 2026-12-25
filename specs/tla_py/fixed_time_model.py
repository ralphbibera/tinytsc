"""tla-py model: fixed-time background controllers must hold green for 30s.

Mirrors how ``tinytsc/rollout.py`` drives a non-RL ("FixedTime-30s") neighbour:
each second the FSM is asked whether a decision is due, the controller picks the
next phase, and the FSM grants the switch or refuses it.
"""

from typing import Literal

from tinytsc.controllers import FixedTimeController
from tinytsc.fsm import SignalFSM
from tinytsc.types import PhaseObservation, SignalConfig

Protocol = Literal["fast", "native"]

# Mirrors run_rollout: a FixedTime background node holds green for its own
# fixed_time (30s) even under the Fast protocol's 2s decision cadence.
FAST = SignalConfig(
    num_phases=4,
    min_green_seconds=30,
    decision_interval_seconds=2,
    yellow_seconds=5,
    max_green_seconds=30,
)
NATIVE = SignalConfig(
    num_phases=4,
    min_green_seconds=30,
    decision_interval_seconds=30,
    yellow_seconds=5,
    max_green_seconds=30,
)

protocol: Protocol = "fast"
fsm = SignalFSM(FAST if protocol == "fast" else NATIVE)
controller = FixedTimeController()
clock = 0

OBS = tuple(
    PhaseObservation(
        phase_pos=i,
        in_waiting=0.0,
        out_waiting=0.0,
        near_running=0.0,
        eta_weighted_running=0.0,
        close_running=0.0,
        out_total_veh=0.0,
        out_occupancy=0.0,
        is_current=(i == 0),
        age_seconds=0.0,
    )
    for i in range(4)
)


def second() -> None:
    global clock
    if clock > 70:
        return
    clock += 1
    if fsm.is_decision_due() or fsm.is_max_green_reached():
        chosen = controller.select_phase(OBS, fsm.phase)
        fsm.request_switch(chosen)
    fsm.tick()


def fixed_time_holds_green_for_30s() -> bool:
    """A clearing phase must have served at least its 30s fixed-time green."""
    if fsm.mode == "YELLOW":
        return fsm.green_elapsed_seconds >= 30
    return True
