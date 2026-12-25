"""Minimal 5-line drop-in example for CityFlow benchmarks.

Requires CityFlow (`https://github.com/cityflow-project/CityFlow`) and any
CityFlow scenario (`config.json` must set `"rlTrafficLight": true`).

Usage:
    python examples/quickstart_cityflow.py \
        --config path/to/config.json --roadnet path/to/roadnet.json --protocol fast
"""

from __future__ import annotations

import argparse

import cityflow

from tinytsc import CityFlowTinyTSC


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TinyTSC-Kinematic in any CityFlow loop.")
    ap.add_argument("--config", required=True, help="Path to CityFlow config.json")
    ap.add_argument("--roadnet", required=True, help="Path to CityFlow roadnet JSON")
    ap.add_argument("--protocol", choices=["fast", "native"], default="fast")
    ap.add_argument("--seconds", type=int, default=3600)
    ap.add_argument(
        "--intersection-ids",
        default="",
        help="Optional comma-separated intersection IDs for partial deployment",
    )
    args = ap.parse_args()

    ids = [x.strip() for x in args.intersection_ids.split(",") if x.strip()] or None
    eng = cityflow.Engine(args.config, thread_num=1)
    ctrl = CityFlowTinyTSC.from_roadnet(
        args.roadnet,
        protocol=args.protocol,
        intersection_ids=ids,
    )

    for step in range(args.seconds):
        ctrl.step(eng, step)
        eng.next_step()

    print(
        f"Finished {args.seconds}s ({args.protocol}): "
        f"ATT={eng.get_average_travel_time():.2f}s, switches={ctrl.total_switches}"
    )


if __name__ == "__main__":
    main()
