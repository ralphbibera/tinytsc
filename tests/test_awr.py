import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinytsc.awr import (
    ReplayBuffer,
    actor_loss,
    collate_sequences,
    critic_input,
    critic_loss,
    discounted_returns,
    forward_sequence,
    time_scaled_gamma,
)
from tinytsc.features import build_phase_relations
from tinytsc.models.resset import NeighborhoodCritic, TinyTSCResSet
from tinytsc.rollout import NodeTrajectory
from tinytsc.types import IntersectionSpec, PhaseLaneMap


def _tiny_spec() -> IntersectionSpec:
    return IntersectionSpec(
        intersection_id="i0",
        yellow_phase_id=0,
        green_phases=(
            PhaseLaneMap(1, ("r0_0", "r0_1"), ("r2_0",), 40.0, 2.0),
            PhaseLaneMap(2, ("r1_0",), ("r2_0", "r3_0"), 40.0, 1.0),
            PhaseLaneMap(3, ("r1_0",), ("r3_0",), 40.0, 1.0),
        ),
        all_in_lanes=("r0_0", "r0_1", "r1_0"),
    )


def test_phase_relations():
    rel = build_phase_relations(_tiny_spec())
    assert rel.shape == (3, 3)
    assert (np.diag(rel) == 0).all()
    assert rel[1, 2] == 1 and rel[2, 1] == 1  # shared incoming lane
    assert rel[0, 1] == 2 and rel[1, 0] == 2  # shared outgoing lane
    assert rel[0, 2] == 3 and rel[2, 0] == 3  # disjoint


def test_gamma_scaling():
    assert abs(time_scaled_gamma(2.0) - 0.995**2.0) < 1e-9
    assert abs(time_scaled_gamma(30.0) - 0.995**30.0) < 1e-9
    assert time_scaled_gamma(1.0) > time_scaled_gamma(2.0) > time_scaled_gamma(30.0)


def test_semi_mdp_returns_per_step_gamma():
    r = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    g = np.array([0.5, 0.25, 1.0], dtype=np.float64)
    out = discounted_returns(r, g)
    expected = [1.0 + 0.5 * (2.0 + 0.25 * 3.0), 2.0 + 0.25 * 3.0, 3.0]
    assert np.allclose(out, expected, atol=1e-6)


def test_discounted_returns():
    r = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    out = discounted_returns(r, 0.5)
    assert np.allclose(out, [1.0 + 0.5 * 2.0 + 0.25 * 3.0, 2.0 + 0.5 * 3.0, 3.0])


def _traj(
    iid: str, length: int, n_phases: int, n_in: int, n_out: int, proto: str
) -> NodeTrajectory:
    return NodeTrajectory(
        iid=iid,
        protocol=proto,
        in_feats=np.zeros((length, n_phases, n_in, 9), dtype=np.float16),
        in_mask=np.ones((length, n_phases, n_in), dtype=bool),
        out_feats=np.zeros((length, n_phases, n_out, 4), dtype=np.float16),
        out_mask=np.ones((length, n_phases, n_out), dtype=bool),
        phase_feats=np.zeros((length, n_phases, 12), dtype=np.float16),
        anchor=np.arange(length * n_phases, dtype=np.float32).reshape(length, n_phases),
        relations=np.zeros((n_phases, n_phases), dtype=np.int8),
        actions=np.zeros(length, dtype=np.int64),
        phys_actions=np.zeros(length, dtype=np.int64),
        rewards=np.ones(length, dtype=np.float32),
        local_stats=np.zeros((length, 6), dtype=np.float32),
        nbr_stats=np.zeros((length, 8), dtype=np.float32),
        next_targets=np.zeros((length, 3), dtype=np.float32),
        dt=2.0,
    )


def test_replay_and_collate_sequences():
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity_transitions=10_000)
    buf.add(_traj("a", 12, 3, 2, 1, "fast"))
    buf.add(_traj("b", 5, 4, 3, 2, "native"))
    assert len(buf) == 17
    batch = collate_sequences(buf.items, rng, seq_len=4)
    assert batch["in_feats"].shape == (2, 4, 4, 3, 9)
    assert batch["out_feats"].shape == (2, 4, 4, 2, 4)
    assert batch["actions"].shape == (2, 4)
    assert int(batch["mask"].sum()) == 8
    # padded phases repeat the last real phase, never blank rows
    assert torch.allclose(batch["in_mask"][0, 0, 3], batch["in_mask"][0, 0, 2])


def test_actor_loss_bounded_residual_and_grad():
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    model = TinyTSCResSet(use_gru=True)
    critic = NeighborhoodCritic(46)
    aux = torch.nn.Linear(16, 3)
    assert sum(p.numel() for p in critic.parameters()) == 3953
    buf = ReplayBuffer()
    buf.add(_traj("a", 6, 3, 2, 1, "fast"))
    batch = collate_sequences(buf.items, rng, seq_len=4)
    logits, hidden_seq, phys = forward_sequence(model, batch)
    assert torch.allclose(logits, batch["anchor"], atol=1e-6)
    cx = critic_input(hidden_seq, batch)
    assert cx.shape == (1, 4, 46)
    loss, stats = actor_loss(
        logits,
        hidden_seq,
        batch,
        torch.zeros(logits.shape[:2]),
        tau=2.5,
        beta=1.0,
        lambda_kl=0.05,
        aux_head=aux,
    )
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.parameters())
    assert "ess_frac" in stats and np.isfinite(float(loss.detach()))
    vloss, r2 = critic_loss(critic, cx.detach(), batch["returns"], batch["mask"])
    vloss.backward()
    assert np.isfinite(float(r2))
