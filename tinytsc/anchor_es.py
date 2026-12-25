"""Antithetic ES over the protocol-split physics anchor on CRN-paired intersections.

Each candidate anchor (8 scalars for Fast, 8 for Native) is evaluated against
matched AdvMP on the SAME synthetic worlds and flow seed (common random
numbers), and the objective is the mean per-intersection relative AQL change.
Fast and Native are updated independently: Fast parameters only see Fast
episodes, Native parameters only see Native episodes.

Usage:
  python -m tinytsc.anchor_es --iters 12 --workers 7 --out experiments/results/anchor_es.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.anchor import ANCHOR_ADVMP, ANCHOR_ORDER
from tinytsc.job_runner import ensure_scenario, scenario_topology
from tinytsc.jobs import run_jobs_subprocess
from tinytsc.synth import build_curriculum_specs

LO = np.array([0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45])
HI = np.array([3.0, 2.0, 1.0, 2.0, 3.0, 3.0, 2.0, 0.92])
LO16 = np.tile(LO, 2)
HI16 = np.tile(HI, 2)

PROTOCOLS = ("fast", "native")


def theta_from_anchor(anchor_pair: dict[str, dict[str, float]]) -> np.ndarray:
    out = []
    for proto in PROTOCOLS:
        block = anchor_pair[proto]
        out.extend(float(block.get(k, ANCHOR_ADVMP[k])) for k in ANCHOR_ORDER)
    return np.array(out, dtype=np.float64)


def anchor_from_theta(theta: np.ndarray) -> dict[str, dict[str, float]]:
    clipped = np.clip(theta, LO16, HI16)
    pair: dict[str, dict[str, float]] = {}
    for pi, proto in enumerate(PROTOCOLS):
        base = pi * len(ANCHOR_ORDER)
        pair[proto] = {k: round(float(clipped[base + i]), 5) for i, k in enumerate(ANCHOR_ORDER)}
    return pair


def paired_diffs(
    jobs: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    base: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Mean per-intersection relative AQL change vs AdvMP on shared CRN worlds."""
    per_proto: dict[str, list[float]] = {p: [] for p in PROTOCOLS}
    for job in jobs:
        res = results.get(job["job_id"])
        base_nodes = base.get(job["base_id"])
        if res is None or base_nodes is None:
            continue
        for iid, v in res.get("per_node_aql", {}).items():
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
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.20)
    ap.add_argument("--lr", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim-seconds", type=int, default=600)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--train-worlds", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/anchor_es.json")
    ap.add_argument("--out-dir", default="experiments/runs/anchor_es")
    ap.add_argument("--health", default="experiments/health/curriculum.jsonl")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    sc_dir = out_dir / "scenarios"
    job_dir = out_dir / "jobs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    train_specs, val_specs = build_curriculum_specs()
    from tinytsc.world_health import load_health

    health = load_health(args.health)
    if health:
        train_specs = [s for s in train_specs if health.get(s.name, True)]
        val_specs = [s for s in val_specs if health.get(s.name, True)]
    if args.train_worlds > 0:
        train_specs = train_specs[: args.train_worlds]
    train_scens = [ensure_scenario(s, sc_dir) for s in train_specs]
    val_scens = [ensure_scenario(s, sc_dir) for s in val_specs]
    train_topos = [scenario_topology(s) for s in train_scens]
    val_topos = [scenario_topology(s) for s in val_scens]

    def make_jobs(
        scens: list[dict[str, str]],
        topos: list[dict[str, Any]],
        anchor: dict[str, dict[str, float]],
        tag: str,
        base_tag: str,
    ) -> list[dict[str, Any]]:
        jobs = []
        for si, scen in enumerate(scens):
            for pname in PROTOCOLS:
                jobs.append(
                    {
                        "job_id": f"{tag}_{si}_{pname}",
                        "base_id": f"{base_tag}_{si}_{pname}",
                        "scenario_dir": scen["scenario_dir"],
                        "roadnet": scen["roadnet"],
                        "flow": scen["flow"],
                        "protocol": pname,
                        "rl_ids": topos[si]["ids"],
                        "teacher": anchor,
                        "bg": "adv_mp",
                        "anchor_params": anchor,
                        "sim_seconds": args.sim_seconds,
                        "collect": False,
                        "eval_p95": False,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                        "budget_seconds": max(90.0, args.sim_seconds * 0.35),
                    }
                )
        return jobs

    def adv_jobs(scens: list[dict[str, str]], tag: str) -> list[dict[str, Any]]:
        jobs = []
        for si, scen in enumerate(scens):
            for pname in PROTOCOLS:
                jobs.append(
                    {
                        "job_id": f"{tag}_{si}_{pname}",
                        "base_id": f"{tag}_{si}_{pname}",
                        "scenario_dir": scen["scenario_dir"],
                        "roadnet": scen["roadnet"],
                        "flow": scen["flow"],
                        "protocol": pname,
                        "rl_ids": [],
                        "bg": "adv_mp",
                        "anchor_params": None,
                        "sim_seconds": args.sim_seconds,
                        "collect": False,
                        "eval_p95": False,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                        "budget_seconds": max(90.0, args.sim_seconds * 0.35),
                    }
                )
        return jobs

    base_path = out_dir / "adv_baseline_nodes.json"
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        res = run_jobs_subprocess(
            adv_jobs(train_scens, "advtr") + adv_jobs(val_scens, "advva"),
            job_dir=job_dir,
            workers=args.workers,
            budget_for=lambda j: float(j.get("budget_seconds", 120.0)),
        )
        base = {r["job_id"]: r.get("per_node_aql", {}) for r in res}
        base_path.write_text(json.dumps(base, indent=2), encoding="utf-8")

    def score(
        anchor: dict[str, dict[str, float]],
        scens: list[dict[str, str]],
        topos: list[dict[str, Any]],
        tag: str,
        base_tag: str,
    ) -> tuple[dict[str, float], dict[str, float]]:
        jobs = make_jobs(scens, topos, anchor, tag, base_tag)
        res = run_jobs_subprocess(
            jobs,
            job_dir=job_dir,
            workers=args.workers,
            budget_for=lambda j: float(j.get("budget_seconds", 120.0)),
        )
        by_id = {r["job_id"]: r for r in res}
        detail = paired_diffs(jobs, by_id, base)
        return detail, detail

    theta = theta_from_anchor({"fast": ANCHOR_ADVMP, "native": ANCHOR_ADVMP})
    t0 = time.time()
    cur_detail, _ = score(anchor_from_theta(theta), train_scens, train_topos, "init", "advtr")
    val_detail, _ = score(anchor_from_theta(theta), val_scens, val_topos, "initv", "advva")
    print(f"[init] train={cur_detail} val={val_detail} ({time.time() - t0:.0f}s)", flush=True)

    cur_costs = {p: cur_detail[p] for p in PROTOCOLS}
    best = {
        "theta": theta.copy(),
        "train_detail": cur_detail,
        "val_detail": val_detail,
        "iter": 0,
    }

    n = len(ANCHOR_ORDER)
    for it in range(1, args.iters + 1):
        eps = rng.standard_normal(2 * n)
        th_p = np.clip(theta + args.sigma * eps, LO16, HI16)
        th_m = np.clip(theta - args.sigma * eps, LO16, HI16)
        d_p, _ = score(anchor_from_theta(th_p), train_scens, train_topos, f"p{it}", "advtr")
        d_m, _ = score(anchor_from_theta(th_m), train_scens, train_topos, f"m{it}", "advtr")
        step = np.empty(2 * n)
        for pi, proto in enumerate(PROTOCOLS):
            sl = slice(pi * n, (pi + 1) * n)
            sgn = np.sign(d_p[proto] - d_m[proto])
            step[sl] = args.lr * sgn * eps[sl]
        cand = np.clip(theta - step, LO16, HI16)
        d_new, _ = score(anchor_from_theta(cand), train_scens, train_topos, f"t{it}", "advtr")
        accepted = False
        for pi, proto in enumerate(PROTOCOLS):
            sl = slice(pi * n, (pi + 1) * n)
            if d_new[proto] < cur_costs[proto]:
                theta[sl] = cand[sl]
                cur_costs[proto] = d_new[proto]
                accepted = True
        print(
            f"[iter {it}] {'accepted' if accepted else 'rejected'} "
            f"fast={d_new['fast']:.4f} native={d_new['native']:.4f} "
            f"(best fast={cur_costs['fast']:.4f} native={cur_costs['native']:.4f})",
            flush=True,
        )
        if accepted or it % 3 == 0:
            v_detail, _ = score(anchor_from_theta(theta), val_scens, val_topos, f"v{it}", "advva")
            print(f"[iter {it}] val={v_detail}", flush=True)
            with (out_dir / "candidates.jsonl").open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "iter": it,
                            "anchor": anchor_from_theta(theta),
                            "train": d_new,
                            "val": v_detail,
                        }
                    )
                    + "\n"
                )
            if accepted:
                best = {
                    "theta": theta.copy(),
                    "train_detail": d_new,
                    "val_detail": v_detail,
                    "iter": it,
                }

    out = {
        "best_iter": best["iter"],
        "best_anchor": anchor_from_theta(best["theta"]),
        "train_detail": best["train_detail"],
        "val_detail": best["val_detail"],
        "objective": "crn_intersection_paired_relative_aql",
        "settings": {
            "iters": args.iters,
            "sigma": args.sigma,
            "lr": args.lr,
            "seed": args.seed,
            "sim_seconds": args.sim_seconds,
            "train_worlds": args.train_worlds,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("BEST " + json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
