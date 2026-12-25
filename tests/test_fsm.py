"""Unit tests verifying exact green/yellow timing, TLA-ts parity, and controllers."""

from __future__ import annotations

import unittest

from tinytsc.controllers import AdvMPController, PhysicsController, PhysicsParams
from tinytsc.fsm import SignalFSM
from tinytsc.types import PhaseObservation, SignalConfig


class TestSignalFSM(unittest.TestCase):
    def test_fixed_30s_exact_green_and_yellow_cycle(self) -> None:
        """Regression test: 30s green + 5s yellow must NEVER stretch to 55s."""
        fsm = SignalFSM(
            SignalConfig(
                num_phases=4,
                min_green_seconds=30,
                decision_interval_seconds=30,
                yellow_seconds=5,
            )
        )

        switch_steps: list[tuple[int, int, int]] = []
        for step in range(120):
            fsm.assert_invariants()
            if fsm.is_decision_due():
                next_phase = (fsm.phase + 1) % 4
                if fsm.request_switch(next_phase):
                    switch_steps.append((step, fsm.phase, next_phase))
            fsm.tick()

        # Exact transitions at t=30 (0->1), t=65 (1->2), t=100 (2->3): 30s green + 5s yellow each.
        self.assertEqual(switch_steps, [(30, 0, 1), (65, 1, 2), (100, 2, 3)])

    def test_cannot_switch_before_min_green_or_during_yellow(self) -> None:
        fsm = SignalFSM(
            SignalConfig(
                num_phases=2,
                min_green_seconds=10,
                decision_interval_seconds=2,
                yellow_seconds=5,
            )
        )

        for _ in range(10):
            self.assertFalse(fsm.request_switch(1))
            fsm.tick()
            fsm.assert_invariants()

        # At green_elapsed == 10, switch succeeds and enters YELLOW for 5s.
        self.assertTrue(fsm.request_switch(1))
        self.assertEqual(fsm.mode, "YELLOW")
        self.assertEqual(fsm.yellow_remaining_seconds, 5)

        # Requests during yellow must be ignored.
        for remaining in (5, 4, 3, 2, 1):
            self.assertEqual(fsm.yellow_remaining_seconds, remaining)
            self.assertFalse(fsm.request_switch(0))
            completed = fsm.tick()
            fsm.assert_invariants()
            self.assertEqual(completed, remaining == 1)

        self.assertEqual(fsm.mode, "GREEN")
        self.assertEqual(fsm.phase, 1)
        self.assertEqual(fsm.green_elapsed_seconds, 0)

    def test_actuated_2s_poll_after_min_green(self) -> None:
        fsm = SignalFSM(
            SignalConfig(
                num_phases=2,
                min_green_seconds=10,
                decision_interval_seconds=2,
                yellow_seconds=5,
            )
        )

        due_steps: list[int] = []
        for step in range(20):
            if fsm.is_decision_due():
                due_steps.append(step)
            fsm.tick()

        self.assertEqual(due_steps, [10, 12, 14, 16, 18])

    def test_invalid_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            SignalConfig(
                num_phases=2,
                min_green_seconds=15,
                decision_interval_seconds=5,
                max_green_seconds=10,
            )


class TestControllers(unittest.TestCase):
    def test_adv_mp_and_physics_default_parity(self) -> None:
        obs = (
            PhaseObservation(
                phase_pos=0,
                in_waiting=5.0,
                out_waiting=2.0,
                near_running=3.0,
                eta_weighted_running=2.5,
                close_running=2.0,
                out_total_veh=4.0,
                out_occupancy=0.3,
                is_current=True,
                age_seconds=0.0,
            ),
            PhaseObservation(
                phase_pos=1,
                in_waiting=9.0,
                out_waiting=1.0,
                near_running=1.0,
                eta_weighted_running=0.8,
                close_running=0.0,
                out_total_veh=3.0,
                out_occupancy=0.2,
                is_current=False,
                age_seconds=30.0,
            ),
        )
        adv = AdvMPController()
        phys = PhysicsController(PhysicsParams())
        self.assertEqual(adv.select_phase(obs, 0), 1)
        self.assertEqual(phys.select_phase(obs, 0), 1)


if __name__ == "__main__":
    unittest.main()
