"""Physics-anchor configuration split by actuation protocol."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from typing import Protocol as _Protocol

ANCHOR_ORDER = [
    "w_run",
    "w_out",
    "w_out_tot",
    "w_max_lane",
    "w_stay",
    "w_close_stay",
    "occ_brake",
    "occ_thresh",
]

# Exact matched AdvMP: in_waiting + near_running - out_waiting (norm=sum).
ANCHOR_ADVMP: dict[str, float] = {
    "w_run": 1.0,
    "w_out": 1.0,
    "w_out_tot": 0.0,
    "w_max_lane": 0.0,
    "w_stay": 0.0,
    "w_close_stay": 0.0,
    "occ_brake": 0.0,
    "occ_thresh": 0.70,
}


class _ProtocolLike(_Protocol):
    interval: int


def is_anchor_pair(anchor: Any) -> bool:
    return isinstance(anchor, Mapping) and "fast" in anchor and "native" in anchor


def resolve_anchor(anchor: Any, protocol: Any) -> dict[str, float] | None:
    """Return the 8-scalar anchor for this protocol (interval <= 5s => fast)."""
    if anchor is None:
        return None
    if is_anchor_pair(anchor):
        interval = getattr(protocol, "interval", None)
        if interval is None and isinstance(protocol, str):
            interval = 2 if protocol == "fast" else 30
        key = "fast" if (interval or 30) <= 5 else "native"
        return dict(anchor[key])
    return dict(anchor)


def make_pair(
    theta_fast: Mapping[str, float], theta_native: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    return {"fast": dict(theta_fast), "native": dict(theta_native)}
