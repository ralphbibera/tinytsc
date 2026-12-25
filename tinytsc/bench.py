"""Benchmark harness for TinyTSC controllers on synthetic val or the blind real7 suite.

Usage:
  python -m tinytsc.bench --suite real7 --protocols fast,native --controller adv_mp \
      --out experiments/results/base_real7.json
  python -m tinytsc.bench --suite real7 --protocols fast,native --controller ckpt \
      --ckpt experiments/runs/ab2_full_s0/best.pt --out experiments/results/final_real7.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from tinytsc.jobs import run_jobs_subprocess  # noqa: E402
from tinytsc.suites import REAL7, dataset_entry  # noqa: E402
from tinytsc.synth import build_curriculum_specs, generate_scenario  # noqa: E402


def _load_ckpt(path: str) -> dict[str, Any]:
    import torch

    ckpt: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["synth_val", "real7"], default="real7")
    ap.add_argument("--protocols", default="fast,native")
    ap.add_argument(
        "--controller",
        choices=["adv_mp", "fixed", "ckpt", "physics", "kinematic"],
        default="adv_mp",
    )
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--kinematic-json", default="", help="JSON with fast/native kinematic params")
    ap.add_argument("--out", default="experiments/results/bench.json")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sim-seconds", type=int, default=3600)
    ap.add_argument("--datasets", default="", help="comma list of real7 keys (default all)")
    ap.add_argument("--scen-dir", default="experiments/scenarios/val")
    ap.add_argument("--seeds", default="0", help="comma list of flow seeds to average")
    args = ap.parse_args()

    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    scen_dir = Path(args.scen_dir)

    entries: list[dict[str, str]] = []
    if args.suite == "real7":
        keys = [k.strip() for k in args.datasets.split(",") if k.strip()] or [r[0] for r in REAL7]
        entries = [dataset_entry(k) for k in keys]
    else:
        _, val_specs = build_curriculum_specs()
        for spec in val_specs:
            summary = generate_scenario(spec, scen_dir)
            entries.append(
                {
                    "key": spec.name,
                    "label": spec.name,
                    "scenario_dir": summary["dir"],
                    "roadnet": summary["roadnet"],
                    "flow": summary["flow"],
                }
            )

    ckpt: dict[str, Any] | None = None
    if args.controller in ("ckpt", "physics"):
        if not args.ckpt:
            raise SystemExit("--ckpt is required for controller ckpt/physics")
        ckpt = _load_ckpt(args.ckpt)
    kin_doc: dict[str, Any] | None = None
    if args.controller == "kinematic":
        if not args.kinematic_json:
            raise SystemExit("--kinematic-json is required for controller kinematic")
        kin_doc = json.loads(Path(args.kinematic_json).read_text(encoding="utf-8"))

    jobs: list[dict[str, Any]] = []
    for entry in entries:
        for pname in protocols:
            for seed in seeds:
                job: dict[str, Any] = {
                    "job_id": f"{entry['key']}|{pname}|s{seed}",
                    "scenario_dir": entry["scenario_dir"],
                    "roadnet": entry["roadnet"],
                    "flow": entry["flow"],
                    "protocol": pname,
                    "rl_ids": [],
                    "bg": "adv_mp",
                    "sim_seconds": args.sim_seconds,
                    "collect": False,
                    "eval_p95": True,
                    "seed": seed,
                    "fixed_green_seconds": 30,
                }
                if args.controller == "fixed":
                    job["bg"] = "fixed"
                elif args.controller == "ckpt":
                    from tinytsc.runner import parse_roadnet

                    roadnet_path = os.path.join(entry["scenario_dir"], entry["roadnet"])
                    specs, _ = parse_roadnet(roadnet_path)
                    rn_json = json.loads(Path(roadnet_path).read_text(encoding="utf-8"))
                    virtuals = {
                        str(i["id"])
                        for i in rn_json.get("intersections", [])
                        if i.get("virtual", False)
                    }
                    job["rl_ids"] = [
                        s.intersection_id for s in specs if s.intersection_id not in virtuals
                    ]
                    job["state_dict"] = ckpt["state_dict"]
                    job["use_gru"] = ckpt.get("arch", "resset_full") != "resset_nogru"
                    job["anchor_params"] = ckpt.get("anchor_params", {})
                    job["tau"] = None
                    job["sample"] = False
                elif args.controller == "physics":
                    job["rl_ids"] = ["__all_anchor__"]
                    job["teacher"] = ckpt.get("anchor_params", {})
                elif args.controller == "kinematic":
                    from tinytsc.runner import parse_roadnet

                    roadnet_path = os.path.join(entry["scenario_dir"], entry["roadnet"])
                    specs, _ = parse_roadnet(roadnet_path)
                    job["rl_ids"] = [s.intersection_id for s in specs]
                    assert kin_doc is not None
                    block = kin_doc.get(pname, kin_doc)
                    if isinstance(block, dict) and "best" in block and "params" in block["best"]:
                        block = block["best"]["params"]
                    job["kinematic"] = block
                jobs.append(job)

    # For physics/anchor mode, expand rl_ids to all intersections in the scenario.
    for job in jobs:
        if args.controller == "physics":
            roadnet_path = os.path.join(job["scenario_dir"], job["roadnet"])
            from tinytsc.runner import parse_roadnet

            specs, _ = parse_roadnet(roadnet_path)
            job["rl_ids"] = [s.intersection_id for s in specs]

    t0 = time.time()
    job_dir = Path(args.out).parent / f"_jobs_{Path(args.out).stem}"
    results = run_jobs_subprocess(
        jobs,
        job_dir=job_dir,
        workers=args.workers,
        budget_for=lambda j: max(60.0, float(j.get("sim_seconds", 1200)) * 0.10),
        retries=2,
    )
    for res in results:
        m = res["metrics"]
        print(
            f"[{res['job_id']}] att={m['cf_att']:.1f} aql={m['aql_per_inter']:.2f} "
            f"spw={m['spw']:.0f} p95={m.get('p95_trip', 0):.1f} sw={m['switches']:.0f}",
            flush=True,
        )

    by_job = {res["job_id"]: res["metrics"] for res in results}
    per_entry: dict[str, dict[str, float]] = {}
    for job in jobs:
        if job["job_id"] not in by_job:
            continue
        key, pname, _ = job["job_id"].split("|")
        m = by_job[job["job_id"]]
        bucket = per_entry.setdefault(f"{key}|{pname}", {})
        for k, v in m.items():
            bucket[k] = bucket.get(k, 0.0) + float(v) / len(seeds)
    payload = {
        "suite": args.suite,
        "controller": args.controller,
        "ckpt": args.ckpt,
        "protocols": protocols,
        "seeds": seeds,
        "sim_seconds": args.sim_seconds,
        "elapsed_s": round(time.time() - t0, 1),
        "per": per_entry,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved -> {out_path} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
