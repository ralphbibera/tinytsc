"""End-to-end smoke test of rollout + AWR training steps on the stub engine."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, "tests")
import fake_cityflow  # noqa: E402

from tinytsc.awr import (  # noqa: E402
    ReplayBuffer,
    actor_loss,
    collate_sequences,
    critic_input,
    critic_loss,
    forward_sequence,
)
from tinytsc.controllers import AdvMPController, FixedTimeController  # noqa: E402
from tinytsc.models.resset import NeighborhoodCritic, TinyTSCResSet  # noqa: E402
from tinytsc.policy import ResSetBatchPolicy  # noqa: E402
from tinytsc.rollout import PROTOCOLS, run_rollout  # noqa: E402
from tinytsc.synth import ScenarioSpec, generate_scenario  # noqa: E402
from tinytsc.train_awr import ANCHOR_DEFAULT, load_trajectories, run_job  # noqa: E402


def _install_stub() -> None:
    mod = types.ModuleType("cityflow")
    mod.Engine = fake_cityflow.Engine  # type: ignore[attr-defined]
    sys.modules["cityflow"] = mod


def _scenario(tmp_path):
    spec = ScenarioSpec(
        name="smoke",
        seed=5,
        rows=2,
        cols=2,
        block_regime="short_grid",
        ew_block_range=(220.0, 260.0),
        ns_block_range=(220.0, 260.0),
        lanes_ew=3,
        lanes_ns=2,
        speed_ew=12.0,
        speed_ns=12.0,
        demand_regime="light",
        base_rate_per_portal=0.05,
        n_surges=0,
        surge_amp=0.0,
        ew_share=0.5,
        tidal_bias=0.0,
        p_left=0.2,
        p_right=0.15,
        hotspot_prob=0.2,
        sim_seconds=1200,
    )
    summary = generate_scenario(spec, tmp_path)
    return summary


def test_rollout_collects_transitions(tmp_path):
    _install_stub()
    summary = _scenario(tmp_path)
    model = TinyTSCResSet(use_gru=True)
    policy = ResSetBatchPolicy(model, tau=2.5, sample=True, seed=0)
    from tinytsc.runner import parse_roadnet

    specs, _ = parse_roadnet(str(tmp_path / summary["roadnet"]))
    rl_ids = {s.intersection_id for s in specs}
    out = run_rollout(
        scenario_dir=tmp_path,
        roadnet_file=summary["roadnet"],
        flow_file=summary["flow"],
        protocol=PROTOCOLS["fast"],
        rl_ids=rl_ids,
        rl_policy=policy,
        bg_controller=AdvMPController(),
        anchor_params=ANCHOR_DEFAULT,
        sim_seconds=200,
        collect=True,
        eval_p95=True,
    )
    assert len(out.trajectories) == len(rl_ids)
    for traj in out.trajectories.values():
        assert traj.length > 5
        assert traj.in_feats.shape[1] == traj.anchor.shape[1]
        assert np.isfinite(traj.rewards).all()
        assert np.isfinite(traj.anchor).all()
    assert np.isfinite(out.metrics["cf_att"])
    assert len(out.per_node_aql) == len(rl_ids)


def test_run_job_and_awr_step(tmp_path):
    _install_stub()
    summary = _scenario(tmp_path)
    model = TinyTSCResSet(use_gru=False)
    crit = NeighborhoodCritic(46)
    opt_a = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt_c = torch.optim.AdamW(crit.parameters(), lr=1e-3)
    from tinytsc.runner import parse_roadnet

    specs, _ = parse_roadnet(str(tmp_path / summary["roadnet"]))
    ids = [s.intersection_id for s in specs]
    job = {
        "job_id": "unit",
        "scenario_dir": str(tmp_path),
        "roadnet": summary["roadnet"],
        "flow": summary["flow"],
        "protocol": "native",
        "rl_ids": ids,
        "bg": "adv_mrp" if False else "adv_mp",
        "anchor_params": ANCHOR_DEFAULT,
        "sim_seconds": 200,
        "collect": True,
        "eval_p95": False,
        "seed": 0,
        "fixed_green_seconds": 30,
        "state_dict": {k: v.clone() for k, v in model.state_dict().items()},
        "use_gru": False,
        "tau": 2.0,
        "sample": True,
        "save_dir": str(tmp_path / "traj"),
    }
    res = run_job(job)
    buf = ReplayBuffer()
    for traj in load_trajectories(res):
        buf.add(traj)
    assert len(buf) > 0
    rng = np.random.default_rng(0)
    batch = collate_sequences(buf.items, rng, seq_len=6)
    logits, hidden_seq, _ = forward_sequence(model, batch)
    cx = critic_input(hidden_seq, batch)
    loss_v, _ = critic_loss(crit, cx.detach(), batch["returns"], batch["mask"])
    opt_c.zero_grad()
    loss_v.backward()
    opt_c.step()
    with torch.no_grad():
        adv = batch["returns"] - crit(cx.detach())
    loss_a, stats = actor_loss(
        logits,
        hidden_seq,
        batch,
        adv,
        tau=2.0,
        beta=1.0,
        lambda_kl=0.05,
    )
    opt_a.zero_grad()
    loss_a.backward()
    opt_a.step()
    assert np.isfinite(float(loss_a.detach()))
    assert stats["loss_kl"] >= 0.0


def test_fixed_time_background_holds_30s_in_fast_protocol(tmp_path):
    """Regression: a FixedTime-30s neighbour must not be cut at Fast min_green (10s)."""
    _install_stub()
    summary = _scenario(tmp_path)
    out = run_rollout(
        scenario_dir=tmp_path,
        roadnet_file=summary["roadnet"],
        flow_file=summary["flow"],
        protocol=PROTOCOLS["fast"],
        rl_ids=set(),
        bg_controller=FixedTimeController(),
        anchor_params=ANCHOR_DEFAULT,
        sim_seconds=120,
        collect=False,
        fixed_green_seconds=30,
    )
    # 30s green + 5s yellow per phase => at most 3 switches per node in 120s.
    assert out.metrics["switches"] <= 3 * out.metrics["n_nodes"]


def test_kinematic_advmp_matches_bg_advmp_timing_parity(tmp_path):
    """Regression: AdvMP baseline and Kinematic(KINEMATIC_ADVMP) must share exact FSM cadence."""
    from tinytsc.kinematic import KINEMATIC_ADVMP, KinematicPolicy
    from tinytsc.runner import parse_roadnet

    _install_stub()
    summary = _scenario(tmp_path)
    specs, _ = parse_roadnet(str(tmp_path / summary["roadnet"]))
    all_ids = {s.intersection_id for s in specs}
    for pname in ("fast", "native"):
        base = run_rollout(
            scenario_dir=tmp_path,
            roadnet_file=summary["roadnet"],
            flow_file=summary["flow"],
            protocol=PROTOCOLS[pname],
            rl_ids=set(),
            bg_controller=AdvMPController(),
            sim_seconds=180,
            collect=False,
            fixed_green_seconds=30,
        )
        cand = run_rollout(
            scenario_dir=tmp_path,
            roadnet_file=summary["roadnet"],
            flow_file=summary["flow"],
            protocol=PROTOCOLS[pname],
            rl_ids=all_ids,
            rl_policy=KinematicPolicy(KINEMATIC_ADVMP),
            bg_controller=AdvMPController(),
            sim_seconds=180,
            collect=False,
            fixed_green_seconds=30,
        )
        assert cand.metrics["switches"] == base.metrics["switches"], (
            pname,
            cand.metrics,
            base.metrics,
        )
        assert abs(cand.metrics["cf_att"] - base.metrics["cf_att"]) < 1e-6, (
            pname,
            cand.metrics,
            base.metrics,
        )
