"""Partial-deployment audit: single node, random subsets, and all nodes.

Usage:
  python -m tinytsc.bench_partial --datasets hz2,jn1,ny2x \
      --modes single,subset25,subset50,all --bg fixed30,adv_mp \
      --ckpt experiments/runs/ab2_full_s0/best.pt --out experiments/results/partial_rollout.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from tinytsc.jobs import run_jobs_subprocess  # noqa: E402
from tinytsc.rollout import parse_neighbors  # noqa: E402
from tinytsc.runner import parse_roadnet  # noqa: E402
from tinytsc.suites import dataset_entry  # noqa: E402


def _topology(entry: dict[str, str]) -> tuple[list[str], list[str], dict[str, tuple[str, ...]]]:
    roadnet_path = os.path.join(entry["scenario_dir"], entry["roadnet"])
    specs, _ = parse_roadnet(roadnet_path)
    ids = [s.intersection_id for s in specs]
    adj = parse_neighbors(roadnet_path)
    interior = [i for i in ids if len(adj.get(i, ())) >= 4]
    return ids, interior, adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hz2,jn1,ny2x")
    ap.add_argument("--protocols", default="fast,native")
    ap.add_argument("--modes", default="single,subset25,subset50,all")
    ap.add_argument("--bg", default="fixed30,adv_mp")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--kinematic-json", default="")
    ap.add_argument("--scen-dir", default="", help="if set, load synthetic scenarios from this dir")
    ap.add_argument("--out", default="experiments/results/partial_rollout.json")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sim-seconds", type=int, default=3600)
    ap.add_argument("--n-single", type=int, default=5)
    ap.add_argument("--n-masks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.ckpt and not args.kinematic_json:
        raise SystemExit("provide either --ckpt or --kinematic-json")
    ckpt: dict[str, Any] | None = None
    if args.ckpt:
        import torch

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    kin_doc = (
        json.loads(Path(args.kinematic_json).read_text(encoding="utf-8"))
        if args.kinematic_json
        else None
    )
    rng = np.random.default_rng(args.seed)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bgs = [b.strip() for b in args.bg.split(",") if b.strip()]

    def _resolve_entry(dkey: str) -> dict[str, str]:
        if args.scen_dir:
            sdir = Path(args.scen_dir)
            meta_p = sdir / f"meta_{dkey}.json"
            if meta_p.exists():
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                return {
                    "key": dkey,
                    "label": dkey,
                    "scenario_dir": str(sdir),
                    "roadnet": m["roadnet"],
                    "flow": m["flow"],
                }
        return dataset_entry(dkey)

    jobs: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}
    for dkey in datasets:
        entry = _resolve_entry(dkey)
        ids, interior, adj = _topology(entry)
        for pname in protocols:
            for bg in bgs:
                base_job_id = f"{dkey}|{pname}|{bg}|none"
                jobs.append(
                    {
                        "job_id": base_job_id,
                        "scenario_dir": entry["scenario_dir"],
                        "roadnet": entry["roadnet"],
                        "flow": entry["flow"],
                        "protocol": pname,
                        "rl_ids": [],
                        "bg": "fixed" if bg == "fixed30" else "adv_mp",
                        "sim_seconds": args.sim_seconds,
                        "collect": False,
                        "eval_p95": False,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                    }
                )
                meta[base_job_id] = {"dataset": dkey, "protocol": pname, "bg": bg, "mode": "none"}

                def _job(
                    job_id: str,
                    rl_ids: list[str],
                    extra: dict[str, Any] | None = None,
                    *,
                    _entry: dict[str, str] = entry,
                    _pname: str = pname,
                    _bg: str = bg,
                ) -> dict[str, Any]:
                    j: dict[str, Any] = {
                        "job_id": job_id,
                        "scenario_dir": _entry["scenario_dir"],
                        "roadnet": _entry["roadnet"],
                        "flow": _entry["flow"],
                        "protocol": _pname,
                        "rl_ids": rl_ids,
                        "bg": "fixed" if _bg == "fixed30" else "adv_mp",
                        "sim_seconds": args.sim_seconds,
                        "collect": False,
                        "eval_p95": False,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                    }
                    if kin_doc is not None:
                        block = kin_doc.get(_pname, kin_doc)
                        if (
                            isinstance(block, dict)
                            and "best" in block
                            and "params" in block["best"]
                        ):
                            block = block["best"]["params"]
                        j["kinematic"] = block
                    else:
                        assert ckpt is not None
                        j["state_dict"] = ckpt["state_dict"]
                        j["use_gru"] = ckpt.get("arch", "resset_full") != "resset_nogru"
                        j["anchor_params"] = ckpt.get("anchor_params", {})
                        j["tau"] = None
                        j["sample"] = False
                    if extra:
                        j.update(extra)
                    return j

                for mode in modes:
                    if mode == "single":
                        pool_nodes = interior or ids
                        k_single = min(args.n_single, len(pool_nodes))
                        chosen_idx = rng.choice(len(pool_nodes), size=k_single, replace=False)
                        for idx in sorted(int(x) for x in chosen_idx):
                            target = str(pool_nodes[idx])
                            jid = f"{dkey}|{pname}|{bg}|single|{target}"
                            jobs.append(_job(jid, [target]))
                            meta[jid] = {
                                "dataset": dkey,
                                "protocol": pname,
                                "bg": bg,
                                "mode": "single",
                                "target": target,
                                "neighbors": list(adj.get(target, ())),
                            }
                    elif mode in ("subset25", "subset50"):
                        frac = 0.25 if mode == "subset25" else 0.50
                        k_nodes = max(1, int(round(frac * len(ids))))
                        for m in range(args.n_masks):
                            chosen = sorted(
                                str(x) for x in rng.choice(len(ids), size=k_nodes, replace=False)
                            )
                            rl = [ids[int(i)] for i in chosen]
                            jid = f"{dkey}|{pname}|{bg}|{mode}|m{m}"
                            jobs.append(_job(jid, rl))
                            meta[jid] = {
                                "dataset": dkey,
                                "protocol": pname,
                                "bg": bg,
                                "mode": mode,
                                "mask": rl,
                            }
                    elif mode == "all":
                        jid = f"{dkey}|{pname}|{bg}|all"
                        jobs.append(_job(jid, ids))
                        meta[jid] = {"dataset": dkey, "protocol": pname, "bg": bg, "mode": "all"}
                    else:
                        raise SystemExit(f"unknown mode {mode}")

    results: dict[str, dict[str, Any]] = {}
    job_dir = Path(args.out).parent / f"_jobs_{Path(args.out).stem}"
    raw_res = run_jobs_subprocess(
        jobs,
        job_dir=job_dir,
        workers=args.workers,
        budget_for=lambda j: max(60.0, float(j.get("sim_seconds", 1200)) * 0.08),
        retries=2,
    )
    for res in raw_res:
        results[res["job_id"]] = res
        m = res["metrics"]
        print(
            f"[{res['job_id']}] att={m['cf_att']:.1f} aql={m['aql_per_inter']:.2f} "
            f"spw={m['spw']:.0f} sw={m['switches']:.0f}",
            flush=True,
        )

    records: list[dict[str, Any]] = []
    for job in jobs:
        jid = job["job_id"]
        if jid not in results:
            continue
        m = results[jid]["metrics"]
        per_node = results[jid].get("per_node_aql", {})
        base = results.get(f"{meta[jid]['dataset']}|{meta[jid]['protocol']}|{meta[jid]['bg']}|none")
        rec: dict[str, Any] = {"job_id": jid, **meta[jid], "metrics": m}
        if base is not None:
            bm = base["metrics"]
            rec["att_ratio"] = float(m["cf_att"] / max(1e-9, bm["cf_att"]))
            rec["aql_ratio"] = float(m["aql_per_inter"] / max(1e-9, bm["aql_per_inter"]))
            rec["spw_ratio"] = float(m["spw"] / max(1e-9, bm["spw"])) if bm["spw"] > 0 else 0.0
        if meta[jid]["mode"] == "single" and base is not None:
            target = meta[jid]["target"]
            nb = meta[jid]["neighbors"]
            bn = base.get("per_node_aql", {})
            if bn and target in per_node:
                rec["target_aql_ratio"] = float(per_node[target] / max(1e-9, bn[target]))
                rec["neighbor_aql_ratio"] = (
                    float(np.mean([per_node[j] / max(1e-9, bn[j]) for j in nb if j in per_node]))
                    if nb
                    else 1.0
                )
        records.append(rec)

    payload = {
        "ckpt": args.ckpt,
        "seed": args.seed,
        "sim_seconds": args.sim_seconds,
        "records": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
