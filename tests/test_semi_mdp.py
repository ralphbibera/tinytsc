import numpy as np
import pytest

pytest.importorskip("torch")

from tinytsc.awr import discounted_returns, gae_advantages, time_scaled_gamma  # noqa: E402

MU = 3.7
SIGMA = 2.0


def _per_second_discount(r1: np.ndarray, gamma1: float) -> float:
    return float(sum(r1[t] * (gamma1**t) for t in range(len(r1))))


def test_bellman_consistency_dt2_vs_dt15_with_nonzero_mean():
    """Semi-MDP returns with gamma_k = gamma1^dt equal the per-second discounted sum."""
    gamma1 = 0.995
    r1 = 0.4 + 0.6 * np.sin(np.arange(60) / 3.0) + MU
    direct = _per_second_discount(r1, gamma1)

    for dt in (2, 15):
        n_steps = len(r1) // dt
        # per-second discounting inside each decision interval
        rewards = np.array(
            [sum(r1[k * dt + j] * (gamma1**j) for j in range(dt)) for k in range(n_steps)],
            dtype=np.float64,
        )
        gammas = np.full(n_steps, time_scaled_gamma(dt), dtype=np.float64)
        got = discounted_returns(rewards, gammas)[0]
        expected = _per_second_discount(r1[: n_steps * dt], gamma1)
        assert abs(got - expected) < 1e-5 * max(1.0, abs(expected))
        assert abs(direct - expected) < 1e-9 * max(1.0, abs(direct))


def test_gae_uses_unshifted_raw_values():
    """With exact raw values the advantage is zero; shift by mu and it is not."""
    reward = np.array([-1.0, -1.0, -1.0])
    gammas = np.array([time_scaled_gamma(2.0)] * 3)
    v_raw = discounted_returns(reward, gammas)
    exact = np.concatenate([v_raw, [0.0]])
    adv_raw = gae_advantages(reward, exact, gammas, lam=0.92)
    assert np.allclose(adv_raw, 0.0, atol=1e-6)

    v_shifted = np.concatenate([(v_raw - MU) / SIGMA, [0.0]])
    adv_shifted = gae_advantages(reward, v_shifted, gammas, lam=0.92)
    assert not np.allclose(adv_shifted, 0.0, atol=1e-3)

    v_rescaled = np.concatenate([MU + SIGMA * ((v_raw - MU) / SIGMA), [0.0]])
    assert np.allclose(gae_advantages(reward, v_rescaled, gammas, lam=0.92), 0.0, atol=1e-6)


def test_gae_bootstraps_raw_next_value_with_lambda_and_terminal():
    """Non-exact raw values: GAE recursion uses raw V_{t+1}, no shift, terminal 0."""
    rewards = np.array([-0.4, 0.9, -1.2, 0.3])
    values = np.array([0.5, -0.2, 1.1, 0.0])
    gammas = np.full(4, time_scaled_gamma(2.0), dtype=np.float64)

    for lam in (0.0, 0.92, 1.0):
        got = gae_advantages(rewards, values, gammas, lam=lam)
        expected = np.zeros(4)
        running = 0.0
        for t in range(3, -1, -1):
            nxt = float(values[t + 1]) if t + 1 < 4 else 0.0
            delta = float(rewards[t]) + float(gammas[t]) * nxt - float(values[t])
            running = delta + float(gammas[t]) * lam * running
            expected[t] = running
        assert np.allclose(got, expected)

    # shifting the critic values by a constant changes the raw-unit GAE
    shifted = values + MU
    assert not np.allclose(
        gae_advantages(rewards, shifted, gammas, lam=0.92),
        gae_advantages(rewards, values, gammas, lam=0.92),
        atol=1e-3,
    )
