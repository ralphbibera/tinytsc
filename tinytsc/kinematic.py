"""Per-lane saturation-capped kinematic scorer with an explicit switch gate.

22 learned scalar parameters per protocol (44 total across Fast and Native;
Fast v3 additionally carries the fixed structural constant ``age_cap = 3.0``).
At ``KINEMATIC_ADVMP`` / ``KINEMATIC_ADVMP_V2`` the scorer reproduces matched
sum-normalized AdvMP exactly:

    S(p) = sum_l (q_l + n_l(0-167m)) - scale_p * sum_m q_out_m

and the switch gate is zero, so ``select()`` reduces to ``argmax_p S(p)`` with
ties kept on the current phase.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

PARAM_NAMES = [
    "w_hold_0",
    "w_hold_1",
    "w_hold_2",
    "w_hold_3",
    "w_sw_0",
    "w_sw_1",
    "w_sw_2",
    "w_sw_3",
    "c_sat",
    "eta_lin",
    "w_out",
    "w_out_tot",
    "w_slow",
    "w_occ",
    "w_age",
    "w_stay",
    "w_imm",
    "w_gap",
]
N_PARAMS = len(PARAM_NAMES)

V2_EXTRA_NAMES = [
    "alpha_lane",
    "w_disch",
    "w_green_decay",
    "w_dq",
]
PARAM_NAMES_V2 = PARAM_NAMES + V2_EXTRA_NAMES
N_PARAMS_V2 = len(PARAM_NAMES_V2)

KINEMATIC_ADVMP: dict[str, float] = {
    "w_hold_0": 1.0,
    "w_hold_1": 1.0,
    "w_hold_2": 1.0,
    "w_hold_3": 0.0,
    "w_sw_0": 1.0,
    "w_sw_1": 1.0,
    "w_sw_2": 1.0,
    "w_sw_3": 0.0,
    "c_sat": 12.0,
    "eta_lin": 1.0,
    "w_out": 1.0,
    "w_out_tot": 0.0,
    "w_slow": 0.0,
    "w_occ": 0.0,
    "w_age": 0.0,
    "w_stay": 0.0,
    "w_imm": 0.0,
    "w_gap": 0.0,
}

KINEMATIC_ADVMP_V2: dict[str, float] = {
    **KINEMATIC_ADVMP,
    "alpha_lane": 1.0,
    "w_disch": 0.0,
    "w_green_decay": 0.0,
    "w_dq": 0.0,
}

OCC_THRESH = 0.72

LO = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.15, 0.30, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0]
)
HI = np.array(
    [2.5, 2.5, 2.5, 0.5, 2.5, 2.5, 2.5, 2.0, 25.0, 1.0, 2.0, 1.0, 1.5, 4.0, 2.0, 6.0, 2.5, 8.0]
)

LO_V2 = np.concatenate([LO, np.array([0.35, 0.0, 0.0, 0.0])])
HI_V2 = np.concatenate([HI, np.array([1.0, 3.0, 3.0, 1.5])])

# V3: physically constrained for sim-to-real zero-shot transfer (monotonic band
# weights enforced in clip_params, bounded age saturation age_cap=3.0, real
# backpressure w_out >= 0.80, bounded w_age <= 0.60, sane w_stay in [-0.5, 2.0]).
LO_V3 = np.array(
    [
        0.5,
        0.0,
        0.0,
        0.0,  # w_hold_0..3 (monotonic: 0 >= 1 >= 2 >= 3)
        0.5,
        0.0,
        0.0,
        0.0,  # w_sw_0..3   (monotonic: 0 >= 1 >= 2 >= 3)
        4.0,
        0.25,  # c_sat, eta_lin
        0.80,
        0.0,
        0.0,
        0.0,  # w_out (>=0.80!), w_out_tot, w_slow, w_occ
        0.0,
        -0.5,
        0.0,
        0.0,  # w_age, w_stay, w_imm, w_gap
        0.55,
        0.0,
        0.0,
        0.0,  # alpha_lane, w_disch, w_green_decay, w_dq
    ]
)
HI_V3 = np.array(
    [
        2.0,
        1.5,
        1.0,
        0.35,  # w_hold_0..3
        2.0,
        1.5,
        1.2,
        0.50,  # w_sw_0..3
        25.0,
        1.0,  # c_sat, eta_lin
        1.80,
        0.60,
        1.5,
        4.0,  # w_out, w_out_tot, w_slow, w_occ
        0.60,
        2.0,
        2.0,
        6.0,  # w_age (<=0.60!), w_stay, w_imm, w_gap
        1.0,
        2.5,
        2.5,
        1.0,  # alpha_lane, w_disch, w_green_decay, w_dq
    ]
)


def bounds_for(
    protocol: str, version: str = "v1"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if version == "v3":
        return LO_V3.copy(), HI_V3.copy()
    lo = (LO_V2 if version == "v2" else LO).copy()
    hi = (HI_V2 if version == "v2" else HI).copy()
    return lo, hi


def clip_params(
    theta: NDArray[np.float64], protocol: str, version: str | None = None
) -> NDArray[np.float64]:
    arr = np.asarray(theta, dtype=np.float64)
    ver = version or ("v2" if arr.shape[0] == N_PARAMS_V2 else "v1")
    lo, hi = bounds_for(protocol, ver)
    out = np.clip(arr, lo, hi)
    if ver == "v3":
        # Enforce physical distance monotonicity: closer bands >= farther bands
        for base in (0, 4):
            out[base + 1] = min(out[base + 1], out[base])
            out[base + 2] = min(out[base + 2], out[base + 1])
            out[base + 3] = min(out[base + 3], out[base + 2])
    return out


def theta_from_dict(p: Mapping[str, float], version: str = "v1") -> NDArray[np.float64]:
    names = PARAM_NAMES_V2 if version in ("v2", "v3") else PARAM_NAMES
    defaults = KINEMATIC_ADVMP_V2 if version in ("v2", "v3") else KINEMATIC_ADVMP
    return np.array([float(p.get(k, defaults[k])) for k in names], dtype=np.float64)


def dict_from_theta(
    theta: NDArray[np.float64], protocol: str = "native", version: str | None = None
) -> dict[str, float]:
    arr = np.asarray(theta, dtype=np.float64)
    ver = version or ("v2" if arr.shape[0] == N_PARAMS_V2 else "v1")
    names = PARAM_NAMES_V2 if ver in ("v2", "v3") else PARAM_NAMES
    v = clip_params(arr, protocol, ver)
    out = {k: round(float(v[i]), 6) for i, k in enumerate(names)}
    if ver == "v3":
        out["age_cap"] = 3.0
    return out


class KinematicScorer:
    """Stateless, simulator-agnostic local phase scorer (~20 us/decision on CPU).

    Accepts a ``KinematicObs`` mapping (see ``tinytsc.types.KinematicObs``) with
    NumPy arrays or nested Python sequences describing one intersection's local
    incoming/outgoing lane queues, distance bands, speeds, and phase ages.
    """

    def __init__(self, params: Mapping[str, float]) -> None:
        v = theta_from_dict(params, version="v2")
        self.w_hold = v[0:4]
        self.w_sw = v[4:8]
        self.c_sat = max(1e-6, float(v[8]))
        self.eta_lin = float(v[9])
        self.w_out = float(v[10])
        self.w_out_tot = float(v[11])
        self.w_slow = float(v[12])
        self.w_occ = float(v[13])
        self.w_age = float(v[14])
        self.w_stay = float(v[15])
        self.w_imm = float(v[16])
        self.w_gap = float(v[17])
        self.alpha_lane = float(v[18])
        self.w_disch = float(v[19])
        self.w_green_decay = float(v[20])
        self.w_dq = float(v[21])
        self.age_cap = float(params.get("age_cap", 0.0))

    def score(self, kin: Mapping[str, Any]) -> NDArray[np.float64]:
        """Compute per-phase pressure + age scores ``S(p)`` of shape ``[P]``."""
        q = np.asarray(kin["in_q"], dtype=np.float64)
        bands = np.asarray(kin["in_bands"], dtype=np.float64)
        in_mask = np.asarray(kin["in_mask"], dtype=np.float64)
        cur = int(kin["cur"])
        n_phases = q.shape[0]

        d_hold = q + (bands * self.w_hold[None, None, :]).sum(axis=-1)
        d_sw = q + (bands * self.w_sw[None, None, :]).sum(axis=-1)
        if self.w_dq != 0.0 and "in_dq" in kin:
            in_dq = np.asarray(kin["in_dq"], dtype=np.float64)
            d_sw = d_sw + self.w_dq * np.maximum(0.0, in_dq)
        is_cur = np.zeros((n_phases, 1), dtype=bool)
        is_cur[cur, 0] = True
        d = np.where(is_cur, d_hold, d_sw)

        eta = self.eta_lin
        phi = (1.0 - eta) * self.c_sat * np.tanh(d / self.c_sat) + eta * d
        phi = phi * in_mask
        in_score = phi.sum(axis=-1)

        out_q = np.asarray(kin["out_q"], dtype=np.float64)
        out_n = np.asarray(kin["out_n"], dtype=np.float64)
        out_cap = np.asarray(kin["out_cap"], dtype=np.float64)
        out_speed = np.asarray(kin["out_speed"], dtype=np.float64)
        out_mask = np.asarray(kin["out_mask"], dtype=np.float64)
        occ = out_n / np.maximum(1.0, out_cap)
        excess = np.maximum(0.0, occ - OCC_THRESH)
        b = (
            self.w_out * out_q
            + self.w_out_tot * out_n
            + self.w_slow * out_cap * occ * (1.0 - out_speed)
            + self.w_occ * out_cap * excess * excess
        )
        scale = np.asarray(kin["scale"], dtype=np.float64)
        out_score = scale * (b * out_mask).sum(axis=-1)

        # Dimensionally balanced lane-count scaling: divides both in and out
        # pressure by n_in^(1 - alpha_lane), preserving zero-pressure equilibrium
        # while interpolating between sum pressure (1.0) and mean pressure (0.0).
        n_in_p = np.maximum(1.0, in_mask.sum(axis=-1))
        lane_div = n_in_p ** (1.0 - self.alpha_lane)
        pressure = (in_score - out_score) / lane_div

        dem = (d * in_mask).sum(axis=-1)
        other = np.ones(n_phases, dtype=np.float64)
        other[cur] = 0.0
        age_units = np.asarray(kin["age"], dtype=np.float64) / 30.0
        if self.age_cap > 0.0:
            age_units = np.minimum(age_units, self.age_cap)
            dem_gate = dem > 0.5
        else:
            dem_gate = dem > 0.0
        age_term = self.w_age * age_units * dem_gate * other

        return np.asarray(pressure + age_term, dtype=np.float64)

    def select(self, kin: Mapping[str, Any]) -> int:
        """Select the next green phase index using ``score()`` + the switch gate ``H_hold``."""
        scores = self.score(kin)
        cur = int(kin["cur"])
        n_phases = scores.shape[0]
        if n_phases <= 1:
            return cur
        others = [p for p in range(n_phases) if p != cur]
        p_star = others[int(np.argmax(scores[others]))]

        q_cur = np.asarray(kin["in_q"], dtype=np.float64)[cur]
        b0_cur = np.asarray(kin["in_bands"], dtype=np.float64)[cur, :, 0]
        mask_cur = np.asarray(kin["in_mask"], dtype=np.float64)[cur]
        near_cur = np.minimum(q_cur + b0_cur, 4.0) * mask_cur
        u_imm = float(near_cur.sum())
        in_speed = kin.get("in_speed")
        u_disch = (
            float((near_cur * np.asarray(in_speed, dtype=np.float64)[cur]).sum())
            if (self.w_disch != 0.0 and in_speed is not None)
            else 0.0
        )
        green_excess = (
            max(0.0, float(kin.get("green_elapsed", 0.0)) - float(kin.get("min_green", 0.0))) / 30.0
            if self.w_green_decay != 0.0
            else 0.0
        )
        h_hold = (
            self.w_stay
            + self.w_imm * u_imm
            + self.w_disch * u_disch
            - (self.w_gap if u_imm < 0.5 else 0.0)
            - self.w_green_decay * green_excess
        )
        if scores[p_star] > scores[cur] + h_hold:
            return int(p_star)
        return cur


class KinematicPolicy:
    """Batch policy adapter for the rollout loop (stateless, no communication)."""

    def __init__(self, params: Mapping[str, float]) -> None:
        self.scorer = KinematicScorer(params)

    def act_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, int]]:
        out: list[dict[str, int]] = []
        for r in requests:
            a = int(self.scorer.select(r["kin"]))
            out.append({"iid": r["iid"], "action": a, "phys_action": a})
        return out
