"""1:1 Python port of specs/signal_fsm.tla.ts & src/signal_fsm.ts.

Tracks green elapsed time per intersection so yellow clearance never eats into
the next phase's minimum green window.
"""

from __future__ import annotations

from tinytsc.types import SignalConfig, SignalMode


class SignalFSM:
    """Formally verified per-intersection traffic signal state machine."""

    def __init__(self, config: SignalConfig, initial_phase: int = 0) -> None:
        if not (0 <= initial_phase < config.num_phases):
            raise ValueError(f"initial_phase {initial_phase} out of range [0, {config.num_phases})")
        self.config = config
        self.mode: SignalMode = "GREEN"
        self.phase: int = initial_phase
        self.pending_phase: int = initial_phase
        self.green_elapsed_seconds: int = 0
        self.yellow_remaining_seconds: int = 0
        self.total_switches: int = 0

    def is_decision_due(self) -> bool:
        """Return True when green time satisfies min_green and decision cadence."""
        if self.mode != "GREEN":
            return False
        if self.green_elapsed_seconds < self.config.min_green_seconds:
            return False
        excess = self.green_elapsed_seconds - self.config.min_green_seconds
        return excess % self.config.decision_interval_seconds == 0

    def is_max_green_reached(self) -> bool:
        """Return True if optional max_green cap has been reached."""
        if self.config.max_green_seconds is None or self.mode != "GREEN":
            return False
        return self.green_elapsed_seconds >= self.config.max_green_seconds

    def request_switch(self, next_phase: int) -> bool:
        """Start yellow transition to next_phase if allowed. Returns True if switched."""
        if not (0 <= next_phase < self.config.num_phases):
            raise ValueError(f"next_phase {next_phase} out of range [0, {self.config.num_phases})")
        if not self.is_decision_due() and not self.is_max_green_reached():
            return False
        if next_phase == self.phase:
            return False

        self.pending_phase = next_phase
        self.mode = "YELLOW"
        self.yellow_remaining_seconds = self.config.yellow_seconds
        self.total_switches += 1
        return True

    def tick(self) -> bool:
        """Advance simulation by 1 second. Returns True when yellow completes into green."""
        if self.mode == "YELLOW":
            self.yellow_remaining_seconds -= 1
            if self.yellow_remaining_seconds <= 0:
                self.phase = self.pending_phase
                self.mode = "GREEN"
                self.green_elapsed_seconds = 0
                self.yellow_remaining_seconds = 0
                return True
            return False

        self.green_elapsed_seconds += 1
        return False

    def assert_invariants(self) -> None:
        """Runtime mirror of the safety invariants in specs/signal_fsm.tla.ts."""
        assert (self.mode == "YELLOW") == (self.yellow_remaining_seconds > 0)
        assert 0 <= self.yellow_remaining_seconds <= self.config.yellow_seconds
        if self.mode == "GREEN":
            assert self.pending_phase == self.phase
        else:
            assert self.pending_phase != self.phase
