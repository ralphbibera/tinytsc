"""One-command CLI to benchmark TinyTSC against Fixed-30s and AdvMP on any CityFlow map.

Usage:
    tinytsc-eval --roadnet path/to/roadnet.json --flow path/to/flow.json \
        --protocol fast --seconds 3600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinytsc.api import load_champion_params
from tinytsc.controllers import AdvMPController, FixedTimeController
from tinytsc.kinematic import KinematicPolicy
from tinytsc.rollout import PROTOCOLS, run_rollout
from tinytsc.runner import parse_roadnet


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Benchmark TinyTSC-Kinematic vs Fixed-30s and matched AdvMP on any CityFlow map."
    )
    ap.add_argument("--roadnet", required=True, help="Path to CityFlow roadnet JSON")
    ap.add_argument("--flow", required=True, help="Path to CityFlow flow JSON")
    ap.add_argument("--protocol", choices=["fast", "native"], default="fast")
    ap.add_argument("--seconds", type=int, default=3600, help="Episode duration in seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default="", help="Optional custom champion weights JSON")
    ap.add_argument("--out", default="", help="Optional path to save JSON summary")
    args = ap.parse_args()

    try:
        import cityflow  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "CityFlow is required for tinytsc-eval. Install CityFlow "
            "(https://github.com/cityflow-project/CityFlow) or use "
            "tinytsc.sumo_adapter / load_champion() for SUMO or custom simulators."
        ) from exc

    rn_path = Path(args.roadnet).resolve()
    fl_path = Path(args.flow).resolve()
    if rn_path.parent != fl_path.parent:
        raise SystemExit(
            f"CityFlow requires roadnet and flow in the same directory "
            f"({rn_path.parent} vs {fl_path.parent})"
        )
    scen_dir = rn_path.parent
    protocol = PROTOCOLS[args.protocol]
    specs, _ = parse_roadnet(rn_path)
    all_ids = {s.intersection_id for s in specs}
    params = load_champion_params(args.protocol, path=args.weights or None)

    runs = [
        ("Fixed-30s", set(), None, FixedTimeController()),
        ("Matched AdvMP", set(), None, AdvMPController()),
        ("TinyTSC-Kinematic", all_ids, KinematicPolicy(params), AdvMPController()),
    ]
    results: dict[str, dict[str, float]] = {}
    for label, rl_ids, policy, bg in runs:
        out = run_rollout(
            scenario_dir=scen_dir,
            roadnet_file=rn_path.name,
            flow_file=fl_path.name,
            protocol=protocol,
            rl_ids=rl_ids,
            rl_policy=policy,
            bg_controller=bg,
            sim_seconds=args.seconds,
            seed=args.seed,
            collect=False,
            eval_p95=True,
            fixed_green_seconds=30,
        )
        results[label] = out.metrics

    adv_att = max(1e-9, results["Matched AdvMP"]["cf_att"])
    fix_att = max(1e-9, results["Fixed-30s"]["cf_att"])
    print(f"\nTinyTSC Benchmark ({args.protocol}, {args.seconds}s, {len(all_ids)} intersections)")
    print(
        f"{'Controller':<20} {'ATT (s)':>9} {'p95 (s)':>9} {'AQL':>8} {'SPW':>6} {'T_grn':>7} {'vs AdvMP':>10} {'vs Fix30':>10}"
    )
    print("-" * 86)
    for label in ("Fixed-30s", "Matched AdvMP", "TinyTSC-Kinematic"):
        m = results[label]
        vs_adv = (m["cf_att"] / adv_att - 1.0) * 100.0
        vs_fix = (m["cf_att"] / fix_att - 1.0) * 100.0
        print(
            f"{label:<20} {m['cf_att']:>9.2f} {m.get('p95_trip', 0.0):>9.1f} "
            f"{m['aql_per_inter']:>8.2f} {m['spw']:>6.0f} {m.get('t_green_mean', 0.0):>6.1f}s "
            f"{vs_adv:>+9.2f}% {vs_fix:>+9.2f}%"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
