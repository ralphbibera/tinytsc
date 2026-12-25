"""Unit tests for PPO ratio/clip math and two-head scale-normalised logits."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinytsc.models.resset import TinyTSCResSet
from tinytsc.policy import ResSetBatchPolicy, policy_logits
from tinytsc.train_ppo import (
    compute_raw_gae,
    kl_anchor_coef,
    ppo_policy_loss,
    standardize_advantages,
)


def test_ppo_ratio_is_one_at_old_policy_and_unchanged_unclipped():
    logp_old = torch.log(torch.tensor([0.5, 0.3, 0.2]))
    adv = torch.tensor([1.0, -2.0, 0.5])
    loss, stats = ppo_policy_loss(logp_old, logp_old, adv, clip=0.15)
    assert torch.allclose(loss, -adv.mean())
    assert stats["ratio_mean"] == 1.0
    assert stats["approx_kl"] == 0.0
    assert stats["clip_frac"] == 0.0

    logp_new = logp_old + torch.tensor([0.05, -0.05, 0.02])
    loss2, stats2 = ppo_policy_loss(logp_new, logp_old, adv, clip=0.15)
    ratio = torch.exp(logp_new - logp_old)
    assert torch.allclose(loss2, -(ratio * adv).mean())
    assert stats2["clip_frac"] == 0.0
    assert abs(stats2["approx_kl"] - float(-(logp_new - logp_old).mean())) < 1e-6


def test_ppo_clips_ratio_beyond_bounds_and_kills_gradient():
    logp_old = torch.zeros(1)
    adv = torch.tensor([1.0])
    logp_new = torch.tensor([0.40], requires_grad=True)  # ratio = exp(0.40) > 1.15
    loss, stats = ppo_policy_loss(logp_new, logp_old, adv, clip=0.15)
    assert torch.allclose(loss, -torch.tensor(1.15))
    loss.backward()
    assert logp_new.grad is not None and abs(float(logp_new.grad)) < 1e-8
    assert stats["clip_frac"] == 1.0

    neg_adv = torch.tensor([-1.0])
    logp_new2 = torch.tensor([-0.40], requires_grad=True)  # ratio = exp(-0.40) < 0.85
    loss2, stats2 = ppo_policy_loss(logp_new2, logp_old, neg_adv, clip=0.15)
    assert torch.allclose(loss2, torch.tensor(0.85))
    loss2.backward()
    assert logp_new2.grad is not None and abs(float(logp_new2.grad)) < 1e-8
    assert stats2["clip_frac"] == 1.0


def test_ppo_keeps_gradient_inside_clip_window():
    logp_old = torch.zeros(1)
    adv = torch.tensor([2.0])
    logp_new = torch.tensor([0.05], requires_grad=True)
    loss, stats = ppo_policy_loss(logp_new, logp_old, adv, clip=0.15)
    ratio = torch.exp(torch.tensor(0.05))
    assert torch.allclose(loss, -(ratio * 2.0))
    loss.backward()
    assert logp_new.grad is not None and float(logp_new.grad) < 0.0
    assert stats["clip_frac"] == 0.0


def test_ppo_mask_weights_terms_only_on_valid_transitions():
    logp_old = torch.zeros(2, 3)
    logp_new = torch.tensor([[0.02, 0.02, 9.0], [-0.02, 9.0, 9.0]])
    adv = torch.tensor([[1.0, 1.0, -50.0], [1.0, -50.0, -50.0]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    loss, stats = ppo_policy_loss(logp_new, logp_old, adv, clip=0.15, mask=mask)
    valid = torch.tensor([0.02, 0.02, -0.02])
    expected = -(torch.exp(valid) * 1.0).mean()
    assert torch.allclose(loss, expected)
    assert abs(stats["clip_frac"]) < 1e-9
    assert abs(stats["ratio_mean"] - float(torch.exp(valid).mean())) < 1e-6


def test_standardize_advantages_is_per_protocol():
    raw = np.array([1.0, 2.0, 3.0, 100.0, 110.0, 120.0])
    protos = ["fast", "fast", "fast", "native", "native", "native"]
    out = standardize_advantages(raw, protos)
    fast = out[:3]
    native = out[3:]
    assert abs(fast.mean()) < 1e-6 and abs(native.mean()) < 1e-6
    assert abs(fast.std() - 1.0) < 1e-4
    assert abs(native.std() - 1.0) < 1e-4
    # native advantages were 100x larger; per-protocol normalisation removes the offset
    assert np.allclose(fast, native)


def test_kl_anchor_coef_schedule_interpolates_to_end():
    assert kl_anchor_coef(1) == 0.02
    assert abs(kl_anchor_coef(20) - 0.005) < 1e-9
    assert abs(kl_anchor_coef(40) - 0.005) < 1e-9
    mid = kl_anchor_coef(10)
    assert 0.005 < mid < 0.02


def test_compute_raw_gae_bootstraps_from_raw_values():
    rewards = np.array([0.5, -1.0, 2.0])
    values = np.array([1.0, 2.0, 0.5])
    raw = compute_raw_gae(rewards, values, dt=2.0, lam=0.92)
    gamma = 0.995**2
    # backward recursion, last step bootstraps against V_{t+1}=0 (terminal)
    delta = rewards + gamma * np.concatenate([values[1:], [0.0]]) - values
    lam = 0.92
    expected = np.zeros(3)
    running = 0.0
    for t in range(2, -1, -1):
        running = delta[t] + gamma * lam * running
        expected[t] = running
    assert np.allclose(raw, expected)

    # lam=1 equals the raw discounted return minus V_t (no mean shift)
    lam1 = compute_raw_gae(rewards, values, dt=2.0, lam=1.0)
    ret = np.zeros(3)
    running = 0.0
    for t in range(2, -1, -1):
        running = rewards[t] + gamma * running
        ret[t] = running
    assert np.allclose(lam1, ret - values)


def test_policy_logits_legacy_and_two_head_scaling():
    scores = torch.tensor([[3.0, 1.0, 0.0, -1.0]])
    anchor = torch.tensor([[2.0, 1.5, 1.0, 0.5]])  # std < 2 -> scale floor 2
    tau = 0.35

    legacy = policy_logits(scores, anchor, tau, two_head=False)
    assert torch.allclose(legacy, scores / tau)

    scaled = policy_logits(scores, anchor, tau, two_head=True)
    assert torch.allclose(scaled, scores / (tau * 2.0))

    wide = torch.tensor([[10.0, 0.0, -5.0, -5.0]])
    wide_anchor = torch.tensor([[5.0, 5.0, -5.0, -5.0]])  # std = 5 > 2
    scaled_wide = policy_logits(wide, wide_anchor, tau, two_head=True)
    assert torch.allclose(scaled_wide, wide / (tau * 5.0))
    probs = torch.softmax(scaled_wide, dim=-1)
    assert torch.allclose(probs, torch.softmax(wide / (tau * 5.0), dim=-1))


def _request(phases: int = 4, lanes_in: int = 3, lanes_out: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    phase_feats = rng.normal(size=(phases, 12)).astype(np.float32)
    phase_feats[:, 3] = 0.0
    phase_feats[1, 3] = 1.0
    return {
        "iid": "n0",
        "in_feats": rng.normal(size=(phases, lanes_in, 9)).astype(np.float32),
        "in_mask": np.ones((phases, lanes_in), dtype=bool),
        "out_feats": rng.normal(size=(phases, lanes_out, 4)).astype(np.float32),
        "out_mask": np.ones((phases, lanes_out), dtype=bool),
        "phase_feats": phase_feats,
        "anchor": rng.normal(size=(phases,)).astype(np.float32),
        "relations": np.full((phases, phases), 3, dtype=np.int64),
    }


def test_resset_policy_two_head_uses_scale_normalised_logits():
    torch.manual_seed(0)
    model = TinyTSCResSet(use_gru=False, two_head=True)
    with torch.no_grad():
        # make the residual and gate heads non-trivial so scores differ from anchor
        model.head2.weight.normal_(0.0, 0.5)
        model.head2.bias.fill_(0.3)
        model.gate2.weight.normal_(0.0, 0.5)
        model.gate2.bias.fill_(0.2)
    policy = ResSetBatchPolicy(model, tau=0.35, sample=False)
    req = _request()
    got = policy.act_batch([req])[0]["action"]

    with torch.no_grad():
        scores, _ = model(
            torch.from_numpy(req["in_feats"][None]),
            torch.from_numpy(req["in_mask"][None]),
            torch.from_numpy(req["out_feats"][None]),
            torch.from_numpy(req["out_mask"][None]),
            torch.from_numpy(req["phase_feats"][None]),
            torch.from_numpy(req["relations"]),
            torch.from_numpy(req["anchor"][None]),
        )
        logits = policy_logits(scores, torch.from_numpy(req["anchor"][None]), 0.35, True)
    expected = int(torch.argmax(logits[0]).item())
    assert got == expected
    # the two-head logits differ from the legacy scores/tau path
    legacy = policy_logits(scores, torch.from_numpy(req["anchor"][None]), 0.35, False)
    assert not torch.allclose(logits, legacy)


def test_resset_policy_legacy_path_unchanged():
    torch.manual_seed(1)
    model = TinyTSCResSet(use_gru=False, two_head=False)
    with torch.no_grad():
        model.head2.weight.normal_(0.0, 0.5)
        model.head2.bias.fill_(0.3)
    policy = ResSetBatchPolicy(model, tau=0.5, sample=False)
    req = _request(seed=3)
    got = policy.act_batch([req])[0]["action"]
    with torch.no_grad():
        scores, _ = model(
            torch.from_numpy(req["in_feats"][None]),
            torch.from_numpy(req["in_mask"][None]),
            torch.from_numpy(req["out_feats"][None]),
            torch.from_numpy(req["out_mask"][None]),
            torch.from_numpy(req["phase_feats"][None]),
            torch.from_numpy(req["relations"]),
            torch.from_numpy(req["anchor"][None]),
        )
        expected = int(torch.argmax(scores[0] / 0.5).item())
    assert got == expected
