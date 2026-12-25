"""Antithetic ES polish of the anchor/gate scalars on top of a trained checkpoint.

Only the protocol-split physics-anchor weights, alpha_res and tau move; neural
weights stay frozen. Objective is the mean per-intersection relative AQL change
against matched AdvMP on the SAME val worlds and flow seed (CRN pairing).
Fast and Native anchors are updated independently.

Usage:
  python -m tinytsc.polish_anchor_es --ckpt experiments/runs/ab2_full_s0/best.pt \
      --iters 10 --out experiments/runs/ab2_full_s0_polished.pt
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from tinytsc.anchor import ANCHOR_ADVMP, ANCHOR_ORDER  # noqa: E402
from tinytsc.synth import build_curriculum_specs  # noqa: E402
from tinytsc.train_awr import (  # noqa: E402
    ensure_scenario,
    run_job,
    scenario_topology,
)

PROTOCOLS = ("fast", "native")
N_ANCHOR = len(ANCHOR_ORDER)
LO = np.array([0.2, 0.2, -1.0, 0.0, 0.0, 0.0, 0.0, 0.4] * 2 + [0.0, 1.0])
HI = np.array([3.0, 2.0, 1.0, 2.0, 3.0, 3.0, 2.0, 0.95] * 2 + [8.0, 4.0])


def _vec(anchor_pair: dict[str, dict[str, float]], alpha: float, tau: float) -> np.ndarray:
    out: list[float] = []
    for proto in PROTOCOLS:
        block = (
            anchor_pair.get(proto, ANCHOR_ADVMP) if isinstance(anchor_pair, dict) else ANCHOR_ADVMP
        )
        out.extend(float(block.get(k, ANCHOR_ADVMP[k])) for k in ANCHOR_ORDER)
    out.extend([float(alpha), float(tau)])
    return np.array(out, dtype=np.float64)


def _unvec(v: np.ndarray) -> tuple[dict[str, dict[str, float]], float, float]:
    clipped = np.clip(v, LO, HI)
    pair: dict[str, dict[str, float]] = {}
    for pi, proto in enumerate(PROTOCOLS):
        base = pi * N_ANCHOR
        pair[proto] = {k: float(clipped[base + i]) for i, k in enumerate(ANCHOR_ORDER)}
    return pair, float(clipped[2 * N_ANCHOR]), float(clipped[2 * N_ANCHOR + 1])


def _paired(
    jobs: list[dict[str, Any]], res: list[dict[str, Any]], base: dict[str, dict[str, float]]
) -> dict[str, float]:
    per_proto: dict[str, list[float]] = {p: [] for p in PROTOCOLS}
    for job, r in zip(jobs, res):
        base_nodes = base.get(job["base_id"])
        if base_nodes is None:
            continue
        for iid, v in r.get("per_node_aql", {}).items():
            b = base_nodes.get(iid)
            if b is None:
                continue
            per_proto[job["protocol"]].append((float(v) - float(b)) / max(float(b), 1.0))
    detail: dict[str, float] = {}
    allv: list[float] = []
    for proto in PROTOCOLS:
        vals = per_proto[proto]
        detail[proto] = float(np.mean(vals)) if vals else float("nan")
        allv.extend(vals)
    detail["mean"] = float(np.mean(allv)) if allv else float("inf")
    detail["n"] = float(len(allv))
    return detail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sim-seconds", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--scen-dir", default="experiments/scenarios/val")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "resset_nogru")
    state_dict = ckpt["state_dict"]
    alpha0 = float(ckpt.get("alpha_res", 2.0))
    tau0 = float(ckpt.get("tau", 2.5))
    theta = _vec(
        ckpt.get("anchor_params", {"fast": ANCHOR_ADVMP, "native": ANCHOR_ADVMP}), alpha0, tau0
    )

    _, val_specs = build_curriculum_specs()
    scen_dir = Path(args.scen_dir)
    val_scens = [ensure_scenario(s, scen_dir) for s in val_specs]
    val_topos = [scenario_topology(s) for s in val_scens]

    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx)

    def _jobs(
        anchor_pair: dict[str, dict[str, float]], tag: str, policy: bool, base_tag: str
    ) -> list[dict[str, Any]]:
        jobs = []
        for si, scen in enumerate(val_scens):
            for pname in PROTOCOLS:
                job: dict[str, Any] = {
                    "job_id": f"{tag}_{si}_{pname}",
                    "base_id": f"{base_tag}_{si}_{pname}",
                    "scenario_dir": scen["scenario_dir"],
                    "roadnet": scen["roadnet"],
                    "flow": scen["flow"],
                    "protocol": pname,
                    "sim_seconds": args.sim_seconds,
                    "collect": False,
                    "eval_p95": False,
                    "seed": 0,
                    "fixed_green_seconds": 30,
                    "anchor_params": anchor_pair if policy else None,
                }
                if not policy:
                    job["rl_ids"] = []
                    job["bg"] = "adv_mp"
                else:
                    job["rl_ids"] = val_topos[si]["ids"]
                    job["bg"] = "adv_mp"
                    job["state_dict"] = state_dict
                    job["use_gru"] = arch != "resset_nogru"
                    job["tau"] = None
                    job["sample"] = False
                jobs.append(job)
        return jobs

    base_jobs = _jobs({}, "adv", False, "adv")
    base_res = list(pool.map(run_job, base_jobs))
    base = {r["job_id"]: r.get("per_node_aql", {}) for r in base_res}

    def score(theta_cand: np.ndarray, tag: str) -> dict[str, float]:
        anchor_pair, _alpha, _tau = _unvec(theta_cand)
        jobs = _jobs(anchor_pair, tag, True, "adv")
        res = list(pool.map(run_job, jobs))
        return _paired(jobs, res, base)

    cur = score(theta, "s0")
    cur_costs = {p: cur[p] for p in PROTOCOLS}
    print(f"[init] val={cur}", flush=True)
    rng = np.random.default_rng(args.seed)
    for it in range(1, args.iters + 1):
        eps = rng.standard_normal(len(theta))
        d_p = score(np.clip(theta + args.sigma * eps, LO, HI), f"p{it}")
        d_m = score(np.clip(theta - args.sigma * eps, LO, HI), f"m{it}")
        step = np.empty(len(theta))
        for pi, proto in enumerate(PROTOCOLS):
            sl = slice(pi * N_ANCHOR, (pi + 1) * N_ANCHOR)
            step[sl] = args.lr * np.sign(d_p[proto] - d_m[proto]) * eps[sl]
        tail = slice(2 * N_ANCHOR, 2 * N_ANCHOR + 2)
        step[tail] = args.lr * np.sign(d_p["mean"] - d_m["mean"]) * eps[tail]
        cand = np.clip(theta - step, LO, HI)
        d_new = score(cand, f"t{it}")
        accepted = False
        for pi, proto in enumerate(PROTOCOLS):
            sl = slice(pi * N_ANCHOR, (pi + 1) * N_ANCHOR)
            if d_new[proto] < cur_costs[proto]:
                theta[sl] = cand[sl]
                cur_costs[proto] = d_new[proto]
                accepted = True
        if d_new["mean"] < cur["mean"] or accepted:
            theta[tail] = cand[tail]
            cur = d_new
        print(
            f"[iter {it}] {'accepted' if accepted else 'rejected'} "
            f"fast={d_new['fast']:.4f} native={d_new['native']:.4f}",
            flush=True,
        )

    anchor_pair, alpha, tau = _unvec(theta)
    ckpt["anchor_params"] = anchor_pair
    ckpt["alpha_res"] = alpha
    ckpt["tau"] = tau
    ckpt["es_polish"] = {
        "val_fast": float(cur_costs["fast"]),
        "val_native": float(cur_costs["native"]),
        "iters": args.iters,
        "sigma": args.sigma,
        "objective": "crn_intersection_paired_relative_aql",
    }
    out = args.out or str(Path(args.ckpt).with_name(Path(args.ckpt).stem + "_polished.pt"))
    torch.save(ckpt, out)
    print(
        json.dumps(
            {
                "out": out,
                "val_fast": cur_costs["fast"],
                "val_native": cur_costs["native"],
                "anchor": anchor_pair,
                "alpha": alpha,
                "tau": tau,
            }
        ),
        flush=True,
    )
    pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
