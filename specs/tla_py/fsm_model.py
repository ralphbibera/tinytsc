"""tla-py model of the shipped ``tinytsc.fsm.SignalFSM``.

Rules mirror the invariants proved in specs/signal_fsm.tla.ts.
"""

from typing import Literal

from tinytsc.fsm import SignalFSM
from tinytsc.types import SignalConfig

Phase = Literal[0, 1, 2]

config = SignalConfig(
    num_phases=3,
    min_green_seconds=10,
    decision_interval_seconds=2,
    yellow_seconds=5,
)
fsm = SignalFSM(config)
switches = 0
ticks = 0
clock = 0
last_switch_clock = -15
last_gap = 15


def request_switch(next_phase: Phase) -> None:
    global switches, last_switch_clock, last_gap
    if ticks > 60:
        return
    before = fsm.total_switches
    fsm.request_switch(next_phase)
    if fsm.total_switches != before:
        switches += 1
        last_gap = clock - last_switch_clock
        last_switch_clock = clock


def tick() -> None:
    global ticks, clock
    if ticks > 60:
        return
    ticks += 1
    clock += 1
    fsm.tick()


def min_green_respected() -> bool:
    if fsm.mode == "YELLOW":
        return fsm.green_elapsed_seconds >= config.min_green_seconds
    return True


def pending_matches_mode() -> bool:
    if fsm.mode == "GREEN":
        return fsm.pending_phase == fsm.phase
    return fsm.pending_phase != fsm.phase


def yellow_timer_matches_mode() -> bool:
    return (fsm.mode == "YELLOW") == (fsm.yellow_remaining_seconds > 0)


def yellow_bounded() -> bool:
    return 0 <= fsm.yellow_remaining_seconds <= config.yellow_seconds


def switch_counter_consistent() -> bool:
    return switches <= fsm.total_switches


def phase_in_range() -> bool:
    return 0 <= fsm.phase < config.num_phases


def consecutive_switches_at_least_min_green_plus_yellow_apart() -> bool:
    return last_gap >= config.min_green_seconds + config.yellow_seconds
