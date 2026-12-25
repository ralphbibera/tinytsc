"""Local (single-intersection) runtime policy wrapper for the ResSet actor."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from tinytsc.models.resset import HIDDEN, TinyTSCResSet


def policy_logits(
    scores: torch.Tensor,
    anchor: torch.Tensor,
    tau: float,
    two_head: bool,
) -> torch.Tensor:
    """Turn model scores into policy logits.

    Legacy checkpoints use ``score / tau``. Two-head checkpoints use the
    scale-normalised logits ``score / (tau * scale)`` with
    ``scale = max(2, std_p(anchor))``, matching ``TinyTSCResSet(two_head=True)``.
    """
    tau = max(float(tau), 0.1)
    if not two_head:
        return scores / tau
    scale = anchor.std(dim=-1, unbiased=False).clamp_min(2.0).unsqueeze(-1)
    return scores / (tau * scale)


class ResSetBatchPolicy:
    """Serves the ResSet actor for the intersections due on one decision tick.

    Non-communicating: each intersection's logits depend only on its own lane
    features, phase features, physics anchor, and its own carried GRU memory.
    """

    def __init__(
        self,
        model: TinyTSCResSet,
        *,
        tau: float | None = None,
        sample: bool = True,
        seed: int = 0,
    ) -> None:
        self.model = model.eval()
        self.tau = tau
        self.sample = sample
        self.rng = np.random.default_rng(seed)
        self.hidden: dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        self.hidden = {}

    @torch.no_grad()
    def act_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, int]]:
        if not requests:
            return []
        b = len(requests)
        p_max = max(int(r["anchor"].shape[0]) for r in requests)
        lin_max = max(int(r["in_mask"].shape[1]) for r in requests)
        lout_max = max(int(r["out_mask"].shape[1]) for r in requests)

        in_feats = np.zeros((b, p_max, lin_max, 9), dtype=np.float32)
        in_mask = np.zeros((b, p_max, lin_max), dtype=bool)
        out_feats = np.zeros((b, p_max, lout_max, 4), dtype=np.float32)
        out_mask = np.zeros((b, p_max, lout_max), dtype=bool)
        phase_feats = np.zeros((b, p_max, 12), dtype=np.float32)
        anchor = np.zeros((b, p_max), dtype=np.float32)
        relations = np.full((p_max, p_max), 3, dtype=np.int64)

        for i, r in enumerate(requests):
            p = int(r["anchor"].shape[0])
            in_feats[i, :p, : r["in_feats"].shape[1]] = r["in_feats"].astype(np.float32)
            in_mask[i, :p, : r["in_mask"].shape[1]] = r["in_mask"]
            out_feats[i, :p, : r["out_feats"].shape[1]] = r["out_feats"].astype(np.float32)
            out_mask[i, :p, : r["out_mask"].shape[1]] = r["out_mask"]
            phase_feats[i, :p] = r["phase_feats"].astype(np.float32)
            anchor[i, :p] = r["anchor"].astype(np.float32)
            for q in range(p, p_max):
                in_feats[i, q] = in_feats[i, p - 1]
                in_mask[i, q] = in_mask[i, p - 1]
                out_feats[i, q] = out_feats[i, p - 1]
                out_mask[i, q] = out_mask[i, p - 1]
                phase_feats[i, q] = phase_feats[i, p - 1]
                anchor[i, q] = anchor[i, p - 1]
            rel = r["relations"]
            relations[: rel.shape[0], : rel.shape[1]] = rel.astype(np.int64)

        hidden = torch.zeros(b, p_max, HIDDEN, dtype=torch.float32)
        for i, r in enumerate(requests):
            prev = self.hidden.get(r["iid"])
            if prev is not None and prev.shape[0] <= p_max:
                hidden[i, : prev.shape[0]] = prev
        scores, hidden = self.model(
            torch.from_numpy(in_feats),
            torch.from_numpy(in_mask),
            torch.from_numpy(out_feats),
            torch.from_numpy(out_mask),
            torch.from_numpy(phase_feats),
            torch.from_numpy(relations),
            torch.from_numpy(anchor),
            hidden,
        )
        for i, r in enumerate(requests):
            p = int(r["anchor"].shape[0])
            self.hidden[r["iid"]] = hidden[i, :p].clone()

        tau = float(self.tau if self.tau is not None else self.model.anchor_params[17].item())
        logits = policy_logits(
            scores, torch.from_numpy(anchor), tau, bool(getattr(self.model, "two_head", False))
        )
        out: list[dict[str, int]] = []
        probs = torch.softmax(logits, dim=-1).numpy()
        for i, r in enumerate(requests):
            p = int(r["anchor"].shape[0])
            pr = probs[i, :p].astype(np.float64)
            pr = pr / max(pr.sum(), 1e-12)
            action = int(self.rng.choice(p, p=pr)) if self.sample else int(np.argmax(pr))
            phys = int(np.argmax(r["anchor"]))
            out.append({"iid": r["iid"], "action": action, "phys_action": phys})
        return out


def load_actor(checkpoint: Mapping[str, Any]) -> tuple[TinyTSCResSet, dict[str, float]]:
    arch = str(checkpoint.get("arch", "resset_full"))
    two_head = bool(checkpoint.get("two_head", False))
    model = TinyTSCResSet(use_gru=(arch != "resset_nogru"), two_head=two_head)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    anchor_params = checkpoint.get("anchor_params", {})
    return model, dict(anchor_params)
