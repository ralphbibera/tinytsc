"""Torch-free CityFlow job runner and scenario helpers.

Used by ``tinytsc.jobs``, ``tinytsc.job_worker``, ``tinytsc.kinematic_cma``,
``tinytsc.bench``, ``tinytsc.bench_partial``, and ``tinytsc.world_health`` so
all pure-NumPy benchmarks and CMA-ES runs work without PyTorch installed.
PyTorch is imported lazily only when a job explicitly supplies a ``state_dict``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.anchor import resolve_anchor
from tinytsc.baselines import (
    EfficientAdvMPPolicy,
    EfficientMPPolicy,
    MaxPressureController,
    SOTLController,
)
from tinytsc.controllers import (
    AdvMPController,
    FixedTimeController,
    PhysicsController,
    PhysicsParams,
)
from tinytsc.rollout import PROTOCOLS, parse_neighbors, run_rollout
from tinytsc.runner import parse_roadnet
from tinytsc.synth import ScenarioSpec, generate_scenario


class _AnchorArgmaxPolicy:
    """Seeding expert: act on the physics anchor score of the given weights."""

    def __init__(self, anchor_params: Mapping[str, float]) -> None:
        self.anchor_params = dict(anchor_params)

    def act_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, int]]:
        out = []
        for r in requests:
            a = int(np.argmax(r["anchor"]))
            out.append({"iid": r["iid"], "action": a, "phys_action": a})
        return out


def _make_bg_controller(kind: str) -> Any:
    if kind == "adv_mp":
        return AdvMPController()
    if kind == "fixed":
        return FixedTimeController()
    if kind == "max_pressure":
        return MaxPressureController()
    if kind == "sotl":
        return SOTLController()
    if kind == "capmp":
        return PhysicsController(
            PhysicsParams(w_run=1.0, w_out=1.0, occ_brake=2.0, occ_thresh=0.70)
        )
    if kind == "es7":
        return PhysicsController(
            PhysicsParams(
                w_run=1.54,
                w_out=0.74,
                w_stay=0.068,
                w_close_stay=0.223,
                occ_brake=0.114,
                occ_thresh=0.70,
            )
        )
    raise ValueError(f"unknown bg controller {kind}")


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: run one CityFlow episode and return data/metrics."""
    protocol = PROTOCOLS[job["protocol"]]
    rl_policy: Any = None
    teacher = resolve_anchor(job.get("teacher"), protocol)
    if teacher is not None:
        rl_policy = _AnchorArgmaxPolicy(teacher)
    elif job.get("state_dict") is not None:
        from tinytsc.models.resset import TinyTSCResSet
        from tinytsc.policy import ResSetBatchPolicy

        model = TinyTSCResSet(
            use_gru=bool(job["use_gru"]), two_head=bool(job.get("two_head", False))
        )
        model.load_state_dict(job["state_dict"])
        model.eval()
        rl_policy = ResSetBatchPolicy(
            model,
            tau=job.get("tau"),
            sample=bool(job.get("sample", True)),
            seed=int(job.get("seed", 0)),
        )
    elif job.get("kinematic") is not None:
        from tinytsc.kinematic import KinematicPolicy

        rl_policy = KinematicPolicy(job["kinematic"])
    elif job.get("policy_kind") == "efficient_mp":
        rl_policy = EfficientMPPolicy()
    elif job.get("policy_kind") == "adv_mp_mean":
        rl_policy = EfficientAdvMPPolicy()
    bg = _make_bg_controller(job["bg"])
    out = run_rollout(
        scenario_dir=job["scenario_dir"],
        roadnet_file=job["roadnet"],
        flow_file=job["flow"],
        protocol=protocol,
        rl_ids=set(job["rl_ids"]),
        rl_policy=rl_policy,
        bg_controller=bg,
        anchor_params=job.get("anchor_params"),
        sim_seconds=int(job["sim_seconds"]),
        seed=int(job.get("seed", 0)),
        fov_in=float(job.get("fov_in", 167.0)),
        fov_out=float(job.get("fov_out", 167.0)),
        collect=bool(job.get("collect", True)),
        eval_p95=bool(job.get("eval_p95", False)),
        fixed_green_seconds=int(job.get("fixed_green_seconds", 30)),
        audit_reward=bool(job.get("audit_reward", False)),
        reward_kind=str(job.get("reward_kind", "flow")),
    )
    traj_files: list[str] = []
    save_dir = job.get("save_dir")
    if save_dir and out.trajectories:
        import pickle

        os.makedirs(save_dir, exist_ok=True)
        for iid, traj in out.trajectories.items():
            path = os.path.join(save_dir, f"{job['job_id']}__{iid}.pkl")
            with open(path, "wb") as f:
                pickle.dump(traj, f)
            traj_files.append(path)
    return {
        "job_id": job["job_id"],
        "metrics": out.metrics,
        "per_node_aql": out.per_node_aql,
        "traj_files": traj_files,
    }


def ensure_scenario(spec: ScenarioSpec, sc_dir: Path) -> dict[str, str]:
    sc_dir.mkdir(parents=True, exist_ok=True)
    meta_path = sc_dir / f"meta_{spec.name}.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "scenario_dir": str(sc_dir),
            "roadnet": meta["roadnet"],
            "flow": meta["flow"],
        }
    summary = generate_scenario(spec, sc_dir)
    return {
        "scenario_dir": str(sc_dir),
        "roadnet": summary["roadnet"],
        "flow": summary["flow"],
    }


def scenario_topology(scen: Mapping[str, str]) -> dict[str, Any]:
    roadnet_path = os.path.join(scen["scenario_dir"], scen["roadnet"])
    specs, _ = parse_roadnet(roadnet_path)
    ids = [s.intersection_id for s in specs]
    adj = parse_neighbors(roadnet_path)
    interior = [i for i in ids if len(adj.get(i, ())) >= 4]
    return {"ids": ids, "interior": interior, "adj": adj}
