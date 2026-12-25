"""Reward-AWT audit: do candidate semi-MDP rewards rank policies like AWT does?

Runs six deterministic policies over healthy synthetic train worlds in both
protocols and reports the Spearman rank correlation between each candidate
reward's discounted return and -AWT.

Usage:
  python -m tinytsc.audit_reward --worlds 6 --sim-seconds 600 --workers 7 \
      --out experiments/results/reward_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.anchor import ANCHOR_ADVMP
from tinytsc.job_runner import ensure_scenario, scenario_topology
from tinytsc.jobs import run_jobs_subprocess
from tinytsc.synth import build_curriculum_specs
from tinytsc.world_health import load_health


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return float("nan")

    def rank(v: list[float]) -> np.ndarray:
        order = np.argsort(np.argsort(np.asarray(v, dtype=np.float64))).astype(np.float64)
        return order

    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx**2).sum() * (ry**2).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def policy_table(b0_anchor: dict[str, float] | None) -> list[tuple[str, dict[str, float] | None]]:
    """(name, anchor weights or None for the true AdvMP controller)."""
    table: list[tuple[str, dict[str, float] | None]] = [
        ("advmp", None),
        ("sticky_w_stay_6", {**ANCHOR_ADVMP, "w_stay": 6.0}),
        ("thrashy_w_stay_-2", {**ANCHOR_ADVMP, "w_stay": -2.0}),
        ("w_run_1.35_w_out_0.65", {**ANCHOR_ADVMP, "w_run": 1.35, "w_out": 0.65}),
        ("occ_brake_2.0", {**ANCHOR_ADVMP, "occ_brake": 2.0}),
    ]
    if b0_anchor:
        table.append(("B0_es_best", b0_anchor))
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--sim-seconds", type=int, default=600)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default="experiments/results/reward_audit.json")
    ap.add_argument("--es-json", default="experiments/results/anchor_es_crn.json")
    ap.add_argument("--health", default="experiments/health/curriculum.jsonl")
    ap.add_argument("--scen-dir", default="experiments/scenarios/curriculum")
    ap.add_argument("--job-dir", default="experiments/runs/audit_reward/jobs")
    ap.add_argument("--protocols", default="fast,native")
    args = ap.parse_args()

    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    health = load_health(args.health)
    train_specs, _ = build_curriculum_specs()
    if health:
        train_specs = [s for s in train_specs if health.get(s.name, True)]
    train_specs = train_specs[: args.worlds]
    scen_dir = Path(args.scen_dir)
    scens = [ensure_scenario(s, scen_dir) for s in train_specs]
    topos = [scenario_topology(s) for s in scens]

    b0_fast = None
    es_path = Path(args.es_json)
    if es_path.exists():
        es = json.loads(es_path.read_text(encoding="utf-8"))
        best = es.get("best_anchor", {})
        if isinstance(best, dict) and "fast" in best:
            b0_fast = best

    jobs: list[dict[str, Any]] = []
    for pname, anchor in policy_table(b0_fast):
        for si, scen in enumerate(scens):
            for proto in protocols:
                job: dict[str, Any] = {
                    "job_id": f"{pname}__{si}__{proto}",
                    "scenario_dir": scen["scenario_dir"],
                    "roadnet": scen["roadnet"],
                    "flow": scen["flow"],
                    "protocol": proto,
                    "sim_seconds": args.sim_seconds,
                    "collect": True,
                    "eval_p95": False,
                    "seed": 0,
                    "fixed_green_seconds": 30,
                    "audit_reward": True,
                    "reward_kind": "flow",
                    "budget_seconds": max(90.0, args.sim_seconds * 0.35),
                }
                if anchor is None:
                    job["rl_ids"] = []
                    job["bg"] = "adv_mp"
                else:
                    job["rl_ids"] = topos[si]["ids"]
                    job["bg"] = "adv_mp"
                    job["teacher"] = anchor
                    job["anchor_params"] = anchor
                jobs.append(job)

    res = run_jobs_subprocess(
        jobs,
        job_dir=Path(args.job_dir),
        workers=args.workers,
        budget_for=lambda j: float(j.get("budget_seconds", 120.0)),
    )
    by_id = {r["job_id"]: r for r in res}

    summary: dict[str, Any] = {
        "worlds": [s.name for s in train_specs],
        "sim_seconds": args.sim_seconds,
        "protocols": {},
    }
    for proto in protocols:
        per_policy: dict[str, dict[str, float]] = {}
        for pname, _ in policy_table(b0_fast):
            atts, flows, delays, sws = [], [], [], []
            for si in range(len(scens)):
                r = by_id.get(f"{pname}__{si}__{proto}")
                if r is None:
                    continue
                m = r["metrics"]
                atts.append(float(m.get("cf_att", float("nan"))))
                flows.append(float(m.get("disc_flow", float("nan"))))
                delays.append(float(m.get("disc_delay", float("nan"))))
                sws.append(float(m.get("switches", 0.0)))
            if atts:
                per_policy[pname] = {
                    "cf_att": float(np.mean(atts)),
                    "disc_flow": float(np.mean(flows)),
                    "disc_delay": float(np.mean(delays)),
                    "switches": float(np.mean(sws)),
                    "n": len(atts),
                }
        names = [n for n in per_policy if np.isfinite(per_policy[n]["cf_att"])]
        neg_att = [-per_policy[n]["cf_att"] for n in names]
        flows = [per_policy[n]["disc_flow"] for n in names]
        delays = [per_policy[n]["disc_delay"] for n in names]
        summary["protocols"][proto] = {
            "policies": per_policy,
            "spearman_flow_vs_neg_awt": spearman(flows, neg_att),
            "spearman_delay_vs_neg_awt": spearman(delays, neg_att),
            "n_policies": len(names),
        }
        print(
            json.dumps(
                {
                    proto: {
                        k: summary["protocols"][proto][k]
                        for k in (
                            "spearman_flow_vs_neg_awt",
                            "spearman_delay_vs_neg_awt",
                            "n_policies",
                        )
                    }
                }
            )
        )
        for n in names:
            p = per_policy[n]
            print(
                f"  {proto:6s} {n:24s} att={p['cf_att']:7.1f} flow={p['disc_flow']:9.3f} "
                f"delay={p['disc_delay']:9.3f} sw={p['switches']:6.1f} n={p['n']}"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
