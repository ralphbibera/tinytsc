"""TinyTSC-ResSet: physics-anchored hierarchical set-attention actor.

Parameter budget (deployed):
  * ResSet-Full  = 4,888 parameters
  * ResSet-NoGRU = 3,256 parameters
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IN_LANE_FEATURES = 9
OUT_LANE_FEATURES = 4
PHASE_FEATURES = 12
HIDDEN = 16


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean and max pool over the lane dimension (dim=-2) with a boolean mask."""
    mask_f = mask.to(h.dtype).unsqueeze(-1)
    denom = mask_f.sum(dim=-2).clamp_min(1.0)
    mean = (h * mask_f).sum(dim=-2) / denom
    neg = torch.finfo(h.dtype).min
    masked = h.masked_fill(~mask.unsqueeze(-1), neg)
    mx = masked.max(dim=-2).values
    any_valid = mask.any(dim=-1, keepdim=True)
    mx = torch.where(any_valid, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=-1)


class TinyTSCResSet(nn.Module):
    """Small, topology-agnostic, communication-free policy.

    Inputs per batch element:
      in_feats:   [B, P, L_in, 9]
      in_mask:    [B, P, L_in] bool
      out_feats:  [B, P, L_out, 4]
      out_mask:   [B, P, L_out] bool
      phase_feats:[B, P, 12]
      conflict:   [P, P] long in {0,1,2,3}
      anchor:     [B, P] physics anchor score
    Returns:
      scores:     [B, P]
      hidden:     [B, P, 16]
    """

    def __init__(self, use_gru: bool = True, two_head: bool = False) -> None:
        super().__init__()
        self.use_gru = use_gru
        self.two_head = bool(two_head)

        # Stage 1a: in-lane DeepSets (121 params)
        self.in_fc = nn.Linear(IN_LANE_FEATURES, 12)
        self.in_attn = nn.Linear(12, 1)

        # Stage 1b: out-lane encoder (40 params)
        self.out_fc = nn.Linear(OUT_LANE_FEATURES, 8)

        # Stage 2: phase/protocol fuse (880 params)
        self.phase_in = nn.Linear(24 + 16 + PHASE_FEATURES, HIDDEN)
        self.phase_ln = nn.LayerNorm(HIDDEN)

        # Stage 3: per-phase memory (1,632 params when enabled)
        self.gru = nn.GRUCell(HIDDEN, HIDDEN) if use_gru else None

        # Stage 4a: conflict-biased self-attention (1,128 params)
        self.attn_ln = nn.LayerNorm(HIDDEN)
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN)
        self.attn_out = nn.Linear(HIDDEN, HIDDEN)
        self.rel_bias = nn.Embedding(4, 2)

        # Stage 4b: phase FFN (hidden trimmed to 18 when the switch-gate head is on)
        ffn_hidden = 18 if self.two_head else 24
        self.ff_ln = nn.LayerNorm(HIDDEN)
        self.ff1 = nn.Linear(HIDDEN, ffn_hidden)
        self.ff2 = nn.Linear(ffn_hidden, HIDDEN)

        # Stage 5: bounded residual head + physics anchor scalars (227 params)
        self.head1 = nn.Linear(HIDDEN, 12)
        self.head2 = nn.Linear(12, 1)
        nn.init.zeros_(self.head2.weight)
        nn.init.zeros_(self.head2.bias)
        # [fast 8 anchor scalars, native 8 anchor scalars, alpha_res, tau, (alpha_gate)]
        params = [
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.70,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.70,
            2.0,
            2.5,
        ]
        if self.two_head:
            # scale-normalized two-head variant: alpha_phase 0.25, tau 0.35, alpha_gate 0.35
            params[16] = 0.25
            params[17] = 0.35
            params.append(0.35)
            self.gate1 = nn.Linear(2 * HIDDEN, 8)
            self.gate2 = nn.Linear(8, 1)
            nn.init.zeros_(self.gate2.weight)
            nn.init.zeros_(self.gate2.bias)
        self.anchor_params = nn.Parameter(torch.tensor(params, dtype=torch.float32))

    def encode_in_lanes(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_fc(feats))  # [B,P,L,12]
        attn_logits = self.in_attn(h).squeeze(-1)  # [B,P,L]
        attn_logits = attn_logits.masked_fill(~mask, torch.finfo(h.dtype).min)
        weights = torch.softmax(attn_logits, dim=-1)
        weights = weights * mask.to(h.dtype)  # zero fully-masked lanes
        attn = torch.sum(weights.unsqueeze(-1) * h, dim=-2)
        max_h = h.masked_fill(~mask.unsqueeze(-1), torch.finfo(h.dtype).min).max(dim=-2).values
        any_valid = mask.any(dim=-1, keepdim=True)
        max_h = torch.where(any_valid, max_h, torch.zeros_like(max_h))
        return torch.cat([attn, max_h], dim=-1)  # [B,P,24]

    def encode_out_lanes(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.out_fc(feats))  # [B,P,L,8]
        return _masked_mean_max(h, mask)  # [B,P,16]

    def forward(
        self,
        in_feats: torch.Tensor,
        in_mask: torch.Tensor,
        out_feats: torch.Tensor,
        out_mask: torch.Tensor,
        phase_feats: torch.Tensor,
        conflict: torch.Tensor,
        anchor: torch.Tensor,
        hidden: torch.Tensor | None = None,
        cur_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, p = phase_feats.shape[:2]
        in_pool = self.encode_in_lanes(in_feats, in_mask)
        out_pool = self.encode_out_lanes(out_feats, out_mask)
        x = torch.cat([in_pool, out_pool, phase_feats], dim=-1)
        x = F.silu(self.phase_ln(self.phase_in(x)))

        if self.gru is not None:
            if hidden is None:
                hidden = torch.zeros(b, p, HIDDEN, device=x.device, dtype=x.dtype)
            h_flat = self.gru(x.reshape(b * p, HIDDEN), hidden.reshape(b * p, HIDDEN))
            x = h_flat.reshape(b, p, HIDDEN)
            hidden = x
        else:
            hidden = x

        # conflict-biased 2-head self-attention
        z = self.attn_ln(x)
        qkv = self.qkv(z).view(b, p, 3, 2, HIDDEN // 2)
        q, k, v = qkv.unbind(dim=2)  # each [B,P,2,8]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(HIDDEN // 2)
        bias = self.rel_bias(conflict.long()).permute(2, 0, 1).unsqueeze(0)  # [1,2,P,P]
        attn = torch.softmax(scores + bias, dim=-1)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(b, p, HIDDEN)
        x = x + self.attn_out(out)

        # phase FFN residual
        x = x + self.ff2(F.silu(self.ff1(self.ff_ln(x))))

        residual = torch.tanh(self.head2(F.silu(self.head1(x))).squeeze(-1) / 2.0)
        if not self.two_head:
            alpha = self.anchor_params[16].clamp_min(0.0)
            scores = anchor + alpha * residual
            return scores, hidden

        # scale-normalised two-head logits on top of the base score A(p) = anchor
        if cur_pos is None:
            cur_pos = phase_feats[..., 3].argmax(dim=-1)
        cur = cur_pos.long().clamp(0, p - 1)
        alpha_phase = self.anchor_params[16].clamp(0.0, 0.75)
        alpha_gate = self.anchor_params[18].clamp(0.0, 0.75)
        scale = anchor.std(dim=-1, unbiased=False).clamp_min(2.0).unsqueeze(-1)
        scores = anchor + alpha_phase * scale * residual
        with torch.no_grad():
            masked = scores.detach().clone()
            idx = torch.arange(b, device=scores.device)
            masked[idx, cur] = float("-inf")
            p_star = masked.argmax(dim=-1)
        h_cur = x[idx, cur]
        h_star = x[idx, p_star]
        gate = torch.tanh(
            self.gate2(F.silu(self.gate1(torch.cat([h_cur, h_star], dim=-1)))).squeeze(-1) / 2.0
        )
        onehot = F.one_hot(cur, num_classes=p).to(scores.dtype)
        scores = scores + onehot * (alpha_gate * scale * gate.unsqueeze(-1))
        return scores, hidden


class NeighborhoodCritic(nn.Module):
    """Training-only centralized value head (3,953 params); discarded at export."""

    def __init__(self, in_dim: int = 46, hidden: int = 48) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln(self.fc1(x)))
        return self.fc3(F.silu(self.fc2(h))).squeeze(-1)
