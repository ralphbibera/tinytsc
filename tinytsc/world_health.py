"""World health pre-screen for synthetic CityFlow scenarios.

A synthetic world is unhealthy when the physics anchor (matched AdvMP) cannot
drain it: vehicles pile up, the queue explodes, or the network gridlocks.
Training on such worlds teaches the residual actor to fight a broken physics,
so they are filtered out before any training round or ES evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.anchor import ANCHOR_ADVMP
from tinytsc.job_runner import _make_bg_controller
from tinytsc.rollout import PROTOCOLS, run_rollout
from tinytsc.synth import (
    ScenarioSpec,
    build_curriculum_specs,
    generate_scenario,
    sample_random_spec,
)

# Health gates (anchor rollouts must clear both protocols).
MAX_STUCK_FRAC = 0.22  # vehicles still in the network at horizon end
MAX_AQL_PER_INTER = 60.0  # mean queued vehicles per intersection (gridlock guard)
MAX_CF_ATT = 900.0  # average travel time (s)

HEALTH_ARGMAX_KEYS = ["stuck_frac", "aql_per_inter", "cf_att", "switches", "n_vehicles"]


def anchor_health(
    scenario_dir: str | Path,
    roadnet_file: str,
    flow_file: str,
    protocol_name: str,
    n_vehicles: int,
    *,
    sim_seconds: int = 1200,
    seed: int = 0,
) -> dict[str, Any]:
    protocol = PROTOCOLS[protocol_name]
    out = run_rollout(
        scenario_dir=scenario_dir,
        roadnet_file=roadnet_file,
        flow_file=flow_file,
        protocol=protocol,
        rl_ids=set(),
        rl_policy=None,
        bg_controller=_make_bg_controller("adv_mp"),
        anchor_params={**ANCHOR_ADVMP},
        sim_seconds=sim_seconds,
        seed=seed,
        collect=False,
    )
    m = out.metrics
    stuck = float(m.get("spw", 0.0)) / max(1.0, float(n_vehicles))
    return {
        "protocol": protocol_name,
        "stuck_frac": stuck,
        "aql_per_inter": float(m.get("aql_per_inter", 0.0)),
        "cf_att": float(m.get("cf_att", 0.0)),
        "switches": float(m.get("switches", 0.0)),
        "n_vehicles": int(n_vehicles),
    }


def judge_health(per_protocol: dict[str, dict[str, Any]]) -> dict[str, Any]:
    reasons: list[str] = []
    for proto, h in per_protocol.items():
        if not np.isfinite(h["cf_att"]) or not np.isfinite(h["aql_per_inter"]):
            reasons.append(f"{proto}:nan")
        if h["stuck_frac"] > MAX_STUCK_FRAC:
            reasons.append(f"{proto}:stuck={h['stuck_frac']:.3f}")
        if h["aql_per_inter"] > MAX_AQL_PER_INTER:
            reasons.append(f"{proto}:aql={h['aql_per_inter']:.2f}")
        if h["cf_att"] > MAX_CF_ATT:
            reasons.append(f"{proto}:att={h['cf_att']:.0f}")
        if h["switches"] < 1.0:
            reasons.append(f"{proto}:no_switches")
    return {"healthy": not reasons, "reasons": reasons}


def screen_spec(
    spec: ScenarioSpec,
    root: Path,
    *,
    protocols: tuple[str, ...] = ("fast", "native"),
    sim_seconds: int = 1200,
    seed: int = 0,
) -> dict[str, Any]:
    out_dir = root / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = generate_scenario(spec, out_dir)
    n_veh = int(summary.get("stats", {}).get("n_vehicles", 0))
    per_protocol = {
        proto: anchor_health(
            out_dir,
            summary["roadnet"],
            summary["flow"],
            proto,
            n_veh,
            sim_seconds=sim_seconds,
            seed=seed,
        )
        for proto in protocols
    }
    verdict = judge_health(per_protocol)
    return {
        "spec": spec.name,
        "seed": spec.seed,
        "topology": spec.topology,
        "n_vehicles": n_veh,
        "protocols": per_protocol,
        **verdict,
    }


def load_health(path: str | Path) -> dict[str, bool]:
    """Read a screen JSONL into {world_name: healthy}."""
    out: dict[str, bool] = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[str(rec.get("spec"))] = bool(rec.get("healthy"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-31", help="start-end or comma list")
    ap.add_argument("--out", default="experiments/health/screen.jsonl")
    ap.add_argument("--scen-dir", default="experiments/scenarios/screen")
    ap.add_argument("--sim-seconds", type=int, default=1200)
    ap.add_argument("--protocols", default="fast,native")
    ap.add_argument(
        "--curriculum", action="store_true", help="screen the train+val curriculum worlds"
    )
    ap.add_argument("--rejudge", default="", help="recompute healthy flags of an existing JSONL")
    args = ap.parse_args()

    if args.rejudge:
        rp = Path(args.rejudge)
        rows = [json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for rec in rows:
            rec.update(judge_health(rec.get("protocols", {})))
        rp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(json.dumps({"rejudged": len(rows), "healthy": sum(1 for r in rows if r["healthy"])}))
        return

    seeds: list[int] = []
    for part in args.seeds.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.scen_dir)
    protocols = tuple(p.strip() for p in args.protocols.split(",") if p.strip())
    specs: list[ScenarioSpec]
    if args.curriculum:
        tr, va = build_curriculum_specs()
        specs = list(tr) + list(va)
        seeds = [s.seed for s in specs]
    else:
        specs = [sample_random_spec(seed) for seed in seeds]

    with out_path.open("a", encoding="utf-8") as f:
        for seed, spec in zip(seeds, specs):
            rec = screen_spec(spec, root, protocols=protocols, sim_seconds=args.sim_seconds)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(json.dumps({"seed": seed, "healthy": rec["healthy"], "reasons": rec["reasons"]}))


if __name__ == "__main__":
    main()
