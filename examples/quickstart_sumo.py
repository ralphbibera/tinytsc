"""Minimal drop-in example for Eclipse SUMO / TraCI / RESCO benchmarks.

Requires Eclipse SUMO (`sumo` on PATH) and `pip install traci`.

Usage:
    python examples/quickstart_sumo.py --sumocfg path/to/city.sumocfg --protocol fast
"""

from __future__ import annotations

import argparse

import traci

from tinytsc import SumoTinyTSC


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TinyTSC-Kinematic in any SUMO/TraCI loop.")
    ap.add_argument("--sumocfg", required=True, help="Path to SUMO .sumocfg file")
    ap.add_argument("--protocol", choices=["fast", "native"], default="fast")
    ap.add_argument("--seconds", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--tls-ids",
        default="",
        help="Optional comma-separated traffic light IDs for partial deployment",
    )
    args = ap.parse_args()

    tls_ids = [x.strip() for x in args.tls_ids.split(",") if x.strip()] or None
    traci.start(
        [
            "sumo",
            "-c",
            args.sumocfg,
            "--step-length",
            "1.0",
            "--seed",
            str(args.seed),
            "--no-warnings",
            "true",
            "--time-to-teleport",
            "-1",
        ]
    )
    try:
        ctrl = SumoTinyTSC(protocol=args.protocol, tls_ids=tls_ids)
        ctrl.attach(traci)
        for step in range(args.seconds):
            ctrl.step(traci, step)
            traci.simulationStep()
            if traci.simulation.getMinExpectedNumber() <= 0 and step > 60:
                break
        print(
            f"Finished {traci.simulation.getTime():.0f}s ({args.protocol}): "
            f"controlled_tls={len(ctrl.tls_map)}, switches={ctrl.total_switches}"
        )
    finally:
        traci.close()


if __name__ == "__main__":
    main()
