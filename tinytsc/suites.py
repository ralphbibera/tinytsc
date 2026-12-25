"""Dataset suite definitions shared by bench and bench_partial."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REAL7: list[tuple[str, str, str, str, str]] = [
    ("hz1", "HZ-1", "LLMTSCS/data/Hangzhou/4_4", "roadnet_4_4.json", "anon_4_4_hangzhou_real.json"),
    (
        "hz2",
        "HZ-2",
        "LLMTSCS/data/Hangzhou/4_4",
        "roadnet_4_4.json",
        "anon_4_4_hangzhou_real_5816.json",
    ),
    ("jn1", "JN-1", "LLMTSCS/data/Jinan/3_4", "roadnet_3_4.json", "anon_3_4_jinan_real.json"),
    ("jn2", "JN-2", "LLMTSCS/data/Jinan/3_4", "roadnet_3_4.json", "anon_3_4_jinan_real_2000.json"),
    ("jn3", "JN-3", "LLMTSCS/data/Jinan/3_4", "roadnet_3_4.json", "anon_3_4_jinan_real_2500.json"),
    (
        "ny2x",
        "NY-196 2x",
        "LLMTSCS/data/NewYork/28_7",
        "roadnet_28_7.json",
        "anon_28_7_newyork_real_double.json",
    ),
    (
        "ny3x",
        "NY-196 3x",
        "LLMTSCS/data/NewYork/28_7",
        "roadnet_28_7.json",
        "anon_28_7_newyork_real_triple.json",
    ),
]


def data_root() -> Path:
    env = os.environ.get("TINYTSC_DATA_ROOT")
    if env:
        return Path(env)
    return REPO_ROOT


def dataset_entry(key: str) -> dict[str, str]:
    for k, label, rel_dir, roadnet, flow in REAL7:
        if k == key:
            base = data_root() / rel_dir
            return {
                "key": k,
                "label": label,
                "scenario_dir": str(base),
                "roadnet": roadnet,
                "flow": flow,
            }
    raise KeyError(f"unknown dataset key {key}")
