"""Tests for the public drop-in TinyTSC API (bundled weights + CityFlowTinyTSC parity)."""

from __future__ import annotations

import json
import sys
import types

sys.path.insert(0, "tests")
import fake_cityflow  # noqa: E402

from tinytsc import (  # noqa: E402
    CityFlowTinyTSC,
    KinematicScorer,
    load_champion,
    load_champion_params,
    load_champion_weights,
)
from tinytsc.controllers import AdvMPController  # noqa: E402
from tinytsc.kinematic import KinematicPolicy  # noqa: E402
from tinytsc.rollout import PROTOCOLS, run_rollout  # noqa: E402
from tinytsc.runner import parse_roadnet  # noqa: E402
from tinytsc.synth import ScenarioSpec, generate_scenario  # noqa: E402


def _install_stub() -> None:
    mod = types.ModuleType("cityflow")
    mod.Engine = fake_cityflow.Engine  # type: ignore[attr-defined]
    sys.modules["cityflow"] = mod


def _scenario(tmp_path):
    spec = ScenarioSpec(
        name="api_smoke",
        seed=7,
        rows=2,
        cols=2,
        block_regime="short_grid",
        ew_block_range=(220.0, 260.0),
        ns_block_range=(220.0, 260.0),
        lanes_ew=3,
        lanes_ns=2,
        speed_ew=12.0,
        speed_ns=12.0,
        demand_regime="moderate",
        base_rate_per_portal=0.08,
        n_surges=1,
        surge_amp=1.0,
        ew_share=0.5,
        tidal_bias=0.0,
        p_left=0.2,
        p_right=0.15,
        hotspot_prob=0.2,
        sim_seconds=1200,
    )
    return generate_scenario(spec, tmp_path)


def test_bundled_champion_weights_load_cleanly():
    doc = load_champion_weights()
    assert doc["total_scalars"] == 44
    for proto in ("fast", "native"):
        params = load_champion_params(proto)
        assert len(params) >= 22
        scorer = load_champion(proto)
        assert isinstance(scorer, KinematicScorer)


def test_cityflow_dropin_matches_rollout_exactly(tmp_path):
    _install_stub()
    summary = _scenario(tmp_path)
    rn_path = tmp_path / summary["roadnet"]
    specs, _ = parse_roadnet(rn_path)
    all_ids = {s.intersection_id for s in specs}

    for proto in ("fast", "native"):
        params = load_champion_params(proto)
        ref = run_rollout(
            scenario_dir=tmp_path,
            roadnet_file=summary["roadnet"],
            flow_file=summary["flow"],
            protocol=PROTOCOLS[proto],
            rl_ids=all_ids,
            rl_policy=KinematicPolicy(params),
            bg_controller=AdvMPController(),
            sim_seconds=200,
            collect=False,
        )

        cfg = tmp_path / f"cfg_{proto}.json"
        cfg.write_text(
            json.dumps(
                {
                    "interval": 1.0,
                    "seed": 0,
                    "dir": str(tmp_path) + "/",
                    "roadnetFile": summary["roadnet"],
                    "flowFile": summary["flow"],
                    "rlTrafficLight": True,
                    "laneChange": True,
                    "saveReplay": False,
                }
            ),
            encoding="utf-8",
        )
        eng = fake_cityflow.Engine(str(cfg), thread_num=1)
        ctrl = CityFlowTinyTSC.from_roadnet(rn_path, protocol=proto)
        for step in range(200):
            ctrl.step(eng, step)
            eng.next_step()

        assert ctrl.total_switches == int(ref.metrics["switches"])
        assert abs(float(eng.get_average_travel_time()) - ref.metrics["cf_att"]) < 1e-6


def test_cityflow_dropin_supports_single_intersection_subset(tmp_path):
    _install_stub()
    summary = _scenario(tmp_path)
    rn_path = tmp_path / summary["roadnet"]
    specs, _ = parse_roadnet(rn_path)
    target = specs[0].intersection_id
    ctrl = CityFlowTinyTSC.from_roadnet(rn_path, protocol="fast", intersection_ids=[target])
    assert list(ctrl.specs.keys()) == [target]


def test_cityflow_dropin_reset_preserves_exact_fsm_timing(tmp_path):
    import pytest

    _install_stub()
    summary = _scenario(tmp_path)
    rn_path = tmp_path / summary["roadnet"]
    cfg = tmp_path / "cfg_reset.json"
    cfg.write_text(
        json.dumps(
            {
                "interval": 1.0,
                "seed": 0,
                "dir": str(tmp_path) + "/",
                "roadnetFile": summary["roadnet"],
                "flowFile": summary["flow"],
                "rlTrafficLight": True,
                "laneChange": True,
                "saveReplay": False,
            }
        ),
        encoding="utf-8",
    )

    eng1 = fake_cityflow.Engine(str(cfg), thread_num=1)
    ctrl_fresh = CityFlowTinyTSC.from_roadnet(rn_path, protocol="fast")
    for step in range(120):
        ctrl_fresh.step(eng1, step)
        eng1.next_step()

    eng2 = fake_cityflow.Engine(str(cfg), thread_num=1)
    ctrl_reset = CityFlowTinyTSC.from_roadnet(rn_path, protocol="fast")
    ctrl_reset.reset(eng2)
    # At step=0 right after reset(eng2), green_elapsed must remain 0 (not 1!)
    ctrl_reset.step(eng2, 0)
    for fsm in ctrl_reset.fsms.values():
        assert fsm.green_elapsed_seconds == 0
    eng2.next_step()
    for step in range(1, 120):
        ctrl_reset.step(eng2, step)
        eng2.next_step()

    assert ctrl_reset.total_switches == ctrl_fresh.total_switches
    assert abs(float(eng2.get_average_travel_time()) - float(eng1.get_average_travel_time())) < 1e-6

    with pytest.raises(ValueError, match="Unknown protocol"):
        CityFlowTinyTSC.from_roadnet(rn_path, protocol="bogus")
    with pytest.raises(ValueError, match="Unknown intersection_ids"):
        CityFlowTinyTSC.from_roadnet(
            rn_path, protocol="fast", intersection_ids=["nonexistent_node"]
        )


def test_kinematic_scorer_accepts_plain_python_lists():
    scorer = load_champion("fast")
    kin = {
        "in_q": [[3.0, 1.0], [0.0, 0.0]],
        "in_bands": [[[1, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 0]]],
        "in_mask": [[True, True], [True, False]],
        "in_speed": [[0.5, 0.5], [0.0, 0.0]],
        "in_dq": [[0.0, 0.0], [0.0, 0.0]],
        "out_q": [[0.0], [0.0]],
        "out_n": [[0.0], [0.0]],
        "out_cap": [[20.0], [20.0]],
        "out_speed": [[1.0], [1.0]],
        "out_mask": [[True], [True]],
        "scale": [2.0, 1.0],
        "age": [0.0, 10.0],
        "cur": 0,
        "green_elapsed": 12.0,
        "min_green": 10.0,
    }
    assert scorer.select(kin) in (0, 1)


def test_pure_numpy_modules_import_without_torch():
    import subprocess

    code = """
import sys

class _BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch intentionally blocked")
        return None

sys.meta_path.insert(0, _BlockTorch())
for mod in (
    "tinytsc",
    "tinytsc.api",
    "tinytsc.cli",
    "tinytsc.baselines",
    "tinytsc.sumo_adapter",
    "tinytsc.kinematic",
    "tinytsc.kinematic_cma",
    "tinytsc.bench",
    "tinytsc.bench_partial",
    "tinytsc.jobs",
    "tinytsc.job_runner",
    "tinytsc.world_health",
):
    __import__(mod)
print("OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_jobs_rejects_duplicate_ids_and_zero_workers(tmp_path):
    import pytest

    from tinytsc.jobs import run_jobs_subprocess

    with pytest.raises(ValueError, match="workers"):
        run_jobs_subprocess(
            [{"job_id": "a"}], job_dir=tmp_path, workers=0, budget_for=lambda _: 5.0
        )
    with pytest.raises(ValueError, match="Duplicate job_id"):
        run_jobs_subprocess(
            [{"job_id": "dup"}, {"job_id": "dup"}],
            job_dir=tmp_path,
            workers=1,
            budget_for=lambda _: 5.0,
        )
