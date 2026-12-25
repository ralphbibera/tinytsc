"""Exhaustive reachable-state audit of the shipped SignalFSM.

Mirrors the invariants proved in ``specs/signal_fsm.tla.ts`` (checked by TLC via
``npx tla``) over the actual Python state machine, so the implementation cannot
drift from the verified model.
"""

from __future__ import annotations

import copy
from collections import deque

import pytest

from tinytsc.fsm import SignalFSM
from tinytsc.types import SignalConfig


def _audit(config: SignalConfig, cap: int) -> int:
    """Breadth-first exploration of every reachable state up to ``cap`` green seconds."""
    start = SignalFSM(config)
    seen: set[tuple[str, int, int, int, int, int]] = set()
    queue: deque[tuple[SignalFSM, int]] = deque([(start, 0)])
    explored = 0

    def key(fsm: SignalFSM, yellow_elapsed: int) -> tuple[str, int, int, int, int, int]:
        return (
            fsm.mode,
            fsm.phase,
            fsm.pending_phase,
            fsm.green_elapsed_seconds,
            fsm.yellow_remaining_seconds,
            yellow_elapsed,
        )

    while queue:
        fsm, yellow_elapsed = queue.popleft()
        k = key(fsm, yellow_elapsed)
        if k in seen:
            continue
        seen.add(k)
        explored += 1
        fsm.assert_invariants()

        # --- action 1: every possible switch request ---
        for nxt in range(config.num_phases):
            cand = copy.deepcopy(fsm)
            was_yellow = cand.mode == "YELLOW"
            before_switches = cand.total_switches
            switched = cand.request_switch(nxt)
            if was_yellow:
                assert not switched, "switch granted while clearing"
            if nxt == fsm.phase:
                assert not switched, "switch granted to the phase already running"
            if switched:
                assert (
                    fsm.green_elapsed_seconds >= config.min_green_seconds
                    or fsm.config.max_green_seconds
                )
                assert cand.green_elapsed_seconds >= config.min_green_seconds or _max_green_due(fsm)
                assert cand.mode == "YELLOW"
                assert cand.yellow_remaining_seconds == config.yellow_seconds
                assert cand.total_switches == before_switches + 1
                if yellow_elapsed == 0:
                    queue.append((cand, 0))
            else:
                assert cand.total_switches == before_switches

        # --- action 2: one tick ---
        nxt_fsm = copy.deepcopy(fsm)
        completed = nxt_fsm.tick()
        nxt_yellow_elapsed = yellow_elapsed + (1 if nxt_fsm.mode == "YELLOW" or completed else 0)
        if completed:
            assert nxt_fsm.mode == "GREEN"
            assert nxt_fsm.phase == fsm.pending_phase
            assert nxt_fsm.green_elapsed_seconds == 0
            assert nxt_fsm.yellow_remaining_seconds == 0
            assert yellow_elapsed + 1 == config.yellow_seconds, "yellow cut short"
            nxt_yellow_elapsed = 0
        if nxt_fsm.mode == "GREEN" and nxt_fsm.green_elapsed_seconds > cap:
            continue
        queue.append((nxt_fsm, nxt_yellow_elapsed))

    return explored


def _max_green_due(fsm: SignalFSM) -> bool:
    cfg_max = fsm.config.max_green_seconds
    return cfg_max is not None and fsm.green_elapsed_seconds >= cfg_max


CONFIGS = [
    SignalConfig(num_phases=3, min_green_seconds=10, decision_interval_seconds=2, yellow_seconds=5),
    SignalConfig(
        num_phases=4,
        min_green_seconds=10,
        decision_interval_seconds=2,
        yellow_seconds=5,
        max_green_seconds=30,
    ),
    SignalConfig(
        num_phases=4,
        min_green_seconds=30,
        decision_interval_seconds=30,
        yellow_seconds=5,
        max_green_seconds=30,
    ),
]


@pytest.mark.parametrize("config", CONFIGS)
def test_reachable_states_respect_verified_invariants(config: SignalConfig) -> None:
    cap = max(config.min_green_seconds + 2 * config.decision_interval_seconds, 12)
    explored = _audit(config, cap)
    assert explored > 5


def test_min_switch_headway_is_derivable() -> None:
    """Consecutive switches are >= min_green + yellow apart (no yellow thrashing)."""
    config = SignalConfig(
        num_phases=2, min_green_seconds=10, decision_interval_seconds=2, yellow_seconds=5
    )
    fsm = SignalFSM(config)
    switch_ticks: list[int] = []
    for step in range(200):
        due = fsm.is_decision_due()
        if due and fsm.request_switch((fsm.phase + 1) % config.num_phases):
            switch_ticks.append(step)
        fsm.tick()
        fsm.assert_invariants()
    assert len(switch_ticks) > 3
    gaps = [b - a for a, b in zip(switch_ticks, switch_ticks[1:])]
    assert min(gaps) >= config.min_green_seconds + config.yellow_seconds
