"""In-process trainer smoke test (stub engine) covering one full AWR round."""

from __future__ import annotations

import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, "tests")
import fake_cityflow  # noqa: E402

from tinytsc import train_awr  # noqa: E402


def test_trainer_one_round(tmp_path):
    mod = types.ModuleType("cityflow")
    mod.Engine = fake_cityflow.Engine  # type: ignore[attr-defined]
    sys.modules["cityflow"] = mod

    out = tmp_path / "run"
    argv = [
        "train_awr",
        "--in-process",
        "--arch",
        "resset_nogru",
        "--rounds",
        "1",
        "--val-every",
        "1",
        "--n-fast",
        "1",
        "--n-native",
        "1",
        "--sim-seconds",
        "80",
        "--val-sim-seconds",
        "80",
        "--steps-per-round",
        "2",
        "--batch-size",
        "2",
        "--seq-len",
        "4",
        "--seed-rounds",
        "0",
        "--limit-train-worlds",
        "1",
        "--limit-val-worlds",
        "1",
        "--out",
        str(out),
    ]
    old = sys.argv
    sys.argv = argv
    try:
        train_awr.main()
    finally:
        sys.argv = old

    assert (out / "best.pt").exists()
    assert (out / "summary.json").exists()
    lines = (out / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert lines
    rec = json.loads(lines[-1])
    assert rec["round"] == 1
    assert "val_fast_ratio" in rec
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["arch"] == "resset_nogru"
