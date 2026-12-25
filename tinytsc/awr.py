"""Off-policy CTDE-AWR: replay buffers, sequence batching, and loss helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from tinytsc.models.resset import IN_LANE_FEATURES, NeighborhoodCritic, TinyTSCResSet
from tinytsc.rollout import NodeTrajectory

GAMMA_1S = 0.995


def time_scaled_gamma(dt_seconds: float) -> float:
    """Semi-MDP step discount: gamma_step = GAMMA_1S ** dt."""
    return float(GAMMA_1S ** max(0.0, float(dt_seconds)))


def discounted_returns(rewards: np.ndarray, gamma: float | np.ndarray) -> np.ndarray:
    """G_t = r_t + gamma_t * G_{t+1}; gamma_t may be a scalar or per-step array."""
    out = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    gammas = np.broadcast_to(np.asarray(gamma, dtype=np.float64), rewards.shape)
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + float(gammas[t]) * running
        out[t] = running
    return out


def gae_advantages(
    rewards: np.ndarray, values: np.ndarray, gammas: np.ndarray, lam: float = 0.92
) -> np.ndarray:
    """Raw-unit GAE: delta_t = r_t + gamma_t * V_{t+1} - V_t (no mean shift inside)."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float64)
    running = 0.0
    for t in range(n - 1, -1, -1):
        nxt = float(values[t + 1]) if t + 1 < n else 0.0
        delta = float(rewards[t]) + float(gammas[t]) * nxt - float(values[t])
        running = delta + float(gammas[t]) * lam * running
        adv[t] = running
    return adv


@dataclass
class BufferItem:
    traj: NodeTrajectory
    returns: np.ndarray
    protocol: str


class ReplayBuffer:
    """Fixed-capacity FIFO of per-intersection trajectories for one protocol."""

    def __init__(self, capacity_transitions: int = 120_000) -> None:
        self.capacity = int(capacity_transitions)
        self.items: list[BufferItem] = []
        self.n_transitions = 0

    def __len__(self) -> int:
        return self.n_transitions

    def add(self, traj: NodeTrajectory) -> None:
        dt = float(traj.dt) if traj.dt > 0 else 2.0
        gammas = np.full(len(traj.rewards), time_scaled_gamma(dt), dtype=np.float64)
        ret = discounted_returns(traj.rewards, gammas)
        self.items.append(BufferItem(traj=traj, returns=ret, protocol=traj.protocol))
        self.n_transitions += traj.length
        while self.n_transitions > self.capacity and len(self.items) > 1:
            dropped = self.items.pop(0)
            self.n_transitions -= dropped.traj.length

    def clear(self) -> None:
        self.items.clear()
        self.n_transitions = 0


def _pad_phase(arr: np.ndarray, n_phases: int, axis: int) -> np.ndarray:
    """Pad a phase axis by repeating the last real phase (never a blank row)."""
    cur = arr.shape[axis]
    if cur >= n_phases:
        return arr if cur == n_phases else np.take(arr, range(n_phases), axis=axis)
    pad = np.repeat(np.take(arr, [cur - 1], axis=axis), n_phases - cur, axis=axis)
    return np.concatenate([arr, pad], axis=axis)


def _pad_lanes(arr: np.ndarray, n_lanes: int, axis: int, fill: float | bool) -> np.ndarray:
    cur = arr.shape[axis]
    if cur >= n_lanes:
        return np.take(arr, range(n_lanes), axis=axis) if cur > n_lanes else arr
    pad_shape = arr.shape[:axis] + (n_lanes - cur,) + arr.shape[axis + 1 :]
    pad = np.full(pad_shape, fill, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=axis)


def collate_sequences(
    items: Sequence[BufferItem],
    rng: np.random.Generator,
    seq_len: int = 16,
    gamma: float | None = None,
    stratify_switch: bool = False,
    windows: Sequence[tuple[BufferItem, int, int]] | None = None,
    normalize_returns: bool = True,
) -> dict[str, torch.Tensor]:
    """Build a padded [B, T, ...] batch from randomly windowed trajectories.

    With stratify_switch, Fast windows alternate between ending on a SWITCH and
    ending on a HOLD decision (local_stats[:, 3] carries the switch flag).
    Explicit ``windows`` bypasses random windowing (used by on-policy PPO, which
    must evaluate exactly the windows it collected).
    """
    if windows is None:
        windows = []
        fast_idx = 0
        for item in items:
            n = item.traj.length
            if n <= 0:
                continue
            if n <= seq_len:
                windows.append((item, 0, n))
                if item.traj.protocol == "fast":
                    fast_idx += 1
                continue
            start = int(rng.integers(0, n - seq_len + 1))
            if stratify_switch and item.traj.protocol == "fast":
                want_switch = (fast_idx % 2) == 0
                fast_idx += 1
                flags = item.traj.local_stats[:n, 3] > 0.5
                cand = np.nonzero(flags == want_switch)[0]
                if cand.size > 0:
                    t_end = int(rng.choice(cand))
                    start = max(0, t_end - seq_len + 1)
                    windows.append((item, start, min(n, start + seq_len)))
                    continue
            windows.append((item, start, start + seq_len))
    windows = [w for w in windows if w[2] > w[1]]
    b = len(windows)
    if b == 0:
        raise ValueError("empty batch")
    t_max = max(end - start for _, start, end in windows)
    p_max = max(int(item.traj.anchor.shape[1]) for item, _, _ in windows)
    lin_max = max(int(item.traj.in_mask.shape[2]) for item, _, _ in windows)
    lout_max = max(int(item.traj.out_mask.shape[2]) for item, _, _ in windows)

    in_feats = np.zeros((b, t_max, p_max, lin_max, IN_LANE_FEATURES), dtype=np.float32)
    in_mask = np.zeros((b, t_max, p_max, lin_max), dtype=bool)
    out_feats = np.zeros((b, t_max, p_max, lout_max, 4), dtype=np.float32)
    out_mask = np.zeros((b, t_max, p_max, lout_max), dtype=bool)
    phase_feats = np.zeros((b, t_max, p_max, 12), dtype=np.float32)
    anchor = np.zeros((b, t_max, p_max), dtype=np.float32)
    relations = np.full((b, p_max, p_max), 3, dtype=np.int64)
    actions = np.zeros((b, t_max), dtype=np.int64)
    returns = np.zeros((b, t_max), dtype=np.float32)
    mask = np.zeros((b, t_max), dtype=bool)
    local_stats = np.zeros((b, t_max, 6), dtype=np.float32)
    nbr_stats = np.zeros((b, t_max, 8), dtype=np.float32)
    next_targets = np.zeros((b, t_max, 3), dtype=np.float32)
    protocols = np.zeros((b,), dtype=np.int64)

    for i, (item, start, end) in enumerate(windows):
        tr = item.traj
        n = end - start
        in_feats[i, :n] = _pad_phase(
            _pad_lanes(tr.in_feats[start:end].astype(np.float32), lin_max, 2, 0.0), p_max, 1
        )
        in_mask[i, :n] = _pad_phase(_pad_lanes(tr.in_mask[start:end], lin_max, 2, False), p_max, 1)
        out_feats[i, :n] = _pad_phase(
            _pad_lanes(tr.out_feats[start:end].astype(np.float32), lout_max, 2, 0.0), p_max, 1
        )
        out_mask[i, :n] = _pad_phase(
            _pad_lanes(tr.out_mask[start:end], lout_max, 2, False), p_max, 1
        )
        phase_feats[i, :n] = _pad_phase(tr.phase_feats[start:end].astype(np.float32), p_max, 1)
        anchor[i, :n] = _pad_phase(tr.anchor[start:end].astype(np.float32), p_max, 1)
        p = tr.relations.shape[0]
        relations[i, :p, :p] = tr.relations.astype(np.int64)
        for q in range(p, p_max):
            relations[i, q, q] = 0
            relations[i, q, p - 1] = 3
        actions[i, :n] = tr.actions[start:end]
        returns[i, :n] = item.returns[start:end]
        mask[i, :n] = True
        local_stats[i, :n] = tr.local_stats[start:end]
        nbr_stats[i, :n] = tr.nbr_stats[start:end]
        next_targets[i, :n] = tr.next_targets[start:end]
        protocols[i] = 0 if tr.protocol == "fast" else 1

    if normalize_returns and mask.any():
        valid_returns = returns[mask]
        mu = float(valid_returns.mean())
        sd = float(valid_returns.std()) + 1e-6
        returns = np.where(mask, (returns - mu) / sd, 0.0).astype(np.float32)

    return {
        "in_feats": torch.from_numpy(in_feats),
        "in_mask": torch.from_numpy(in_mask),
        "out_feats": torch.from_numpy(out_feats),
        "out_mask": torch.from_numpy(out_mask),
        "phase_feats": torch.from_numpy(phase_feats),
        "anchor": torch.from_numpy(anchor),
        "relations": torch.from_numpy(relations),
        "actions": torch.from_numpy(actions),
        "returns": torch.from_numpy(returns),
        "mask": torch.from_numpy(mask),
        "local_stats": torch.from_numpy(local_stats),
        "nbr_stats": torch.from_numpy(nbr_stats),
        "next_targets": torch.from_numpy(next_targets),
        "protocols": torch.from_numpy(protocols),
    }


def forward_sequence(
    model: TinyTSCResSet, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the actor over a [B, T, ...] batch; returns logits, hidden, phys_logits."""
    b, t = batch["actions"].shape
    hidden: torch.Tensor | None = None
    logits_steps: list[torch.Tensor] = []
    hidden_steps: list[torch.Tensor] = []
    for k in range(t):
        scores, hidden = model(
            batch["in_feats"][:, k],
            batch["in_mask"][:, k],
            batch["out_feats"][:, k],
            batch["out_mask"][:, k],
            batch["phase_feats"][:, k],
            batch["relations"][0],
            batch["anchor"][:, k],
            hidden,
        )
        logits_steps.append(scores)
        hidden_steps.append(hidden)
    logits = torch.stack(logits_steps, dim=1)
    hidden_seq = torch.stack(hidden_steps, dim=1)
    return logits, hidden_seq, batch["anchor"]


def pool_hidden(hidden_seq: torch.Tensor) -> torch.Tensor:
    """[B, T, P, H] -> [B, T, 2H] mean+max over phases."""
    return torch.cat([hidden_seq.mean(dim=2), hidden_seq.max(dim=2).values], dim=-1)


def critic_input(hidden_seq: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    pooled = pool_hidden(hidden_seq)
    return torch.cat([pooled, batch["local_stats"], batch["nbr_stats"]], dim=-1)


def actor_loss(
    logits: torch.Tensor,
    hidden_seq: torch.Tensor,
    batch: dict[str, torch.Tensor],
    advantages: torch.Tensor,
    *,
    tau: float,
    beta: float,
    lambda_kl: float,
    w_max: float = 20.0,
    aux_head: torch.nn.Module | None = None,
    aux_weight: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """AWR weighted cross-entropy + KL tether to the physics anchor (+ optional aux)."""
    mask = batch["mask"]
    n_valid = mask.sum().clamp_min(1)
    log_pi = F.log_softmax(logits / tau, dim=-1)
    safe_actions = batch["actions"].clamp(0, logits.shape[-1] - 1)
    log_pi_a = log_pi.gather(-1, safe_actions.unsqueeze(-1)).squeeze(-1)
    weights = torch.clamp(torch.exp(advantages / max(beta, 1e-3)), max=w_max)
    loss_awr = -(weights * log_pi_a * mask).sum() / n_valid

    phys_log_pi = F.log_softmax(batch["anchor"] / tau, dim=-1)
    kl = (log_pi.exp() * (log_pi - phys_log_pi)).sum(dim=-1)
    loss_kl = (kl * mask).sum() / n_valid

    loss = loss_awr + lambda_kl * loss_kl
    stats = {"loss_awr": float(loss_awr.detach()), "loss_kl": float(loss_kl.detach())}
    if aux_head is not None:
        pred = aux_head(hidden_seq.mean(dim=2))
        err = ((pred - batch["next_targets"]) ** 2).mean(dim=-1)
        loss_aux = (err * mask).sum() / n_valid
        loss = loss + aux_weight * loss_aux
        stats["loss_aux"] = float(loss_aux.detach())
        with torch.no_grad():
            ess = float((weights * mask).sum() ** 2 / ((weights * mask) ** 2).sum().clamp_min(1e-6))
            stats["ess_frac"] = ess / float(n_valid)
    return loss, stats


def critic_loss(
    critic: NeighborhoodCritic, crit_x: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    v = critic(crit_x)
    diff = (v - returns) * mask
    n = mask.sum().clamp_min(1)
    loss = F.huber_loss(diff, torch.zeros_like(diff), delta=1.0, reduction="sum") / n
    with torch.no_grad():
        r = returns[mask]
        vv = v[mask]
        var = float(r.var(unbiased=False)) if r.numel() > 1 else 0.0
        r2 = 1.0 - float((r - vv).var(unbiased=False)) / var if var > 1e-8 else 0.0
    return loss, torch.tensor(r2, dtype=torch.float32)
