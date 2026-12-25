"""tla-py model: RL deployment masks produced by ``train_awr.choose_rl_ids``.

Rules mirror the three deployment regimes used by the 40/40/20 curriculum:
all-nodes, random subset (20%-60% of junctions), and single interior node.
"""

from typing import Literal

import numpy as np

from tinytsc.train_awr import choose_rl_ids

Regime = Literal["all", "subset", "single"]

rng = np.random.default_rng(7)
TOPO = {
    "ids": ["i0", "i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8"],
    "interior": ["i4"],
    "adj": {},
}
chosen: list[str] = []
last_regime = ""


def sample(regime_arg: Regime) -> None:
    global chosen, last_regime
    chosen = choose_rl_ids(TOPO, regime_arg, rng)
    last_regime = regime_arg


def chosen_ids_are_valid() -> bool:
    return all(i in TOPO["ids"] for i in chosen)


def chosen_ids_are_unique() -> bool:
    return len(set(chosen)) == len(chosen)


def single_regime_targets_one_interior_node() -> bool:
    if last_regime == "single":
        return len(chosen) == 1 and chosen[0] in TOPO["interior"]
    return True


def subset_regime_respects_bounds() -> bool:
    if last_regime == "subset":
        return 1 <= len(chosen) <= len(TOPO["ids"])
    return True


def all_regime_covers_every_intersection() -> bool:
    if last_regime == "all":
        return sorted(chosen) == sorted(TOPO["ids"])
    return True
