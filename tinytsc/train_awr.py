"""Off-policy CTDE-AWR trainer for TinyTSC-ResSet.

Usage:
  python -m tinytsc.train_awr --arch resset_nogru --critic ctde \
      --protocols fast,native --rounds 30 --seed 0 --out experiments/runs/ab1_nogru_s0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from tinytsc.awr import (  # noqa: E402
    ReplayBuffer,
    actor_loss,
    collate_sequences,
    critic_input,
    critic_loss,
    forward_sequence,
)
from tinytsc.baselines import EfficientMPPolicy, MaxPressureController, SOTLController  # noqa: E402
from tinytsc.controllers import (  # noqa: E402
    AdvMPController,
    FixedTimeController,
    PhysicsController,
    PhysicsParams,
)
from tinytsc.jobs import run_jobs_subprocess  # noqa: E402
from tinytsc.models.resset import HIDDEN, NeighborhoodCritic, TinyTSCResSet  # noqa: E402
from tinytsc.policy import ResSetBatchPolicy  # noqa: E402
from tinytsc.rollout import PROTOCOLS, run_rollout  # noqa: E402
from tinytsc.runner import parse_roadnet  # noqa: E402
from tinytsc.synth import ScenarioSpec, build_curriculum_specs, generate_scenario  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

from tinytsc.anchor import ANCHOR_ADVMP, ANCHOR_ORDER, make_pair, resolve_anchor  # noqa: E402

ANCHOR_DEFAULT: dict[str, dict[str, float]] = make_pair(ANCHOR_ADVMP, ANCHOR_ADVMP)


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


def load_trajectories(result: dict[str, Any]) -> list[Any]:
    """Read trajectories written to disk by a worker (keeps the IPC channel small)."""
    import pickle

    out = []
    for path in result.get("traj_files", []):
        with open(path, "rb") as f:
            out.append(pickle.load(f))
        os.remove(path)
    return out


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
    from tinytsc.rollout import parse_neighbors

    adj = parse_neighbors(roadnet_path)
    interior = [i for i in ids if len(adj.get(i, ())) >= 4]
    return {"ids": ids, "interior": interior, "adj": adj}


def choose_rl_ids(topo: Mapping[str, Any], regime: str, rng: np.random.Generator) -> list[str]:
    ids: list[str] = list(topo["ids"])
    n = len(ids)
    if regime == "all" or n <= 1:
        return ids
    if regime == "single":
        pool = topo["interior"] or ids
        return [str(pool[int(rng.integers(0, len(pool)))])]
    # subset: 20%-60% of intersections
    frac = float(rng.uniform(0.2, 0.6))
    k = max(1, int(round(frac * n)))
    idx = rng.choice(n, size=k, replace=False)
    return [ids[int(i)] for i in sorted(idx)]


def _state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def stratified_batch(
    buffers: Mapping[str, ReplayBuffer],
    enabled: list[str],
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
) -> dict[str, torch.Tensor]:
    items = []
    active = [n for n in enabled if len(buffers[n].items) > 0]
    if not active:
        raise RuntimeError("no replay data yet")
    per = max(1, batch_size // len(active))
    for name in active:
        buf = buffers[name]
        idx = rng.integers(0, len(buf.items), size=per)
        items.extend(buf.items[int(i)] for i in idx)
    return collate_sequences(items, rng, seq_len=seq_len, stratify_switch=True)


def _batch_to(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resset_full", "resset_nogru"], default="resset_nogru")
    ap.add_argument("--critic", choices=["ctde", "local"], default="ctde")
    ap.add_argument("--protocols", default="fast,native")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/runs/dev")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-fast", type=int, default=5)
    ap.add_argument("--n-native", type=int, default=5)
    ap.add_argument("--sim-seconds", type=int, default=1200)
    ap.add_argument("--val-sim-seconds", type=int, default=2400)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--steps-per-round", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--lr-actor", type=float, default=5e-4)
    ap.add_argument("--lr-critic", type=float, default=1e-3)
    ap.add_argument("--lambda-kl", type=float, default=0.05)
    ap.add_argument("--kl-decay-round", type=int, default=20)
    ap.add_argument("--lambda-kl-late", type=float, default=0.015)
    ap.add_argument("--alpha-cap-early", type=float, default=4.0)
    ap.add_argument("--alpha-cap-late", type=float, default=8.0)
    ap.add_argument("--seed-rounds", type=int, default=1)
    ap.add_argument("--tau", type=float, default=2.5)
    ap.add_argument("--critic-warmup-steps", type=int, default=150)
    ap.add_argument("--critic-steps-per-actor", type=int, default=2)
    ap.add_argument("--anchor", default="", help="JSON file with 8 anchor physics weights")
    ap.add_argument("--resume", default="", help="checkpoint to warm-start from")
    ap.add_argument("--fov-start-round", type=int, default=10_000)
    ap.add_argument(
        "--in-process", action="store_true", help="run jobs in-process (stub engine tests)"
    )
    ap.add_argument("--limit-train-worlds", type=int, default=0)
    ap.add_argument("--limit-val-worlds", type=int, default=0)
    ap.add_argument("--health", default="experiments/health/curriculum.jsonl")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    sc_dir = out_dir / "scenarios"

    anchor_params: dict[str, dict[str, float]] = {
        "fast": dict(ANCHOR_ADVMP),
        "native": dict(ANCHOR_ADVMP),
    }
    if args.anchor:
        raw = json.loads(Path(args.anchor).read_text(encoding="utf-8"))
        if "fast" in raw and "native" in raw:
            for proto in ("fast", "native"):
                for k in ANCHOR_ORDER:
                    if k in raw[proto]:
                        anchor_params[proto][k] = float(raw[proto][k])
        else:
            for proto in ("fast", "native"):
                for k in ANCHOR_ORDER:
                    if k in raw:
                        anchor_params[proto][k] = float(raw[k])

    use_gru = args.arch != "resset_nogru"
    model = TinyTSCResSet(use_gru=use_gru)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        saved = ckpt.get("anchor_params", {})
        if isinstance(saved, dict) and "fast" in saved and "native" in saved:
            for proto in ("fast", "native"):
                for k in ANCHOR_ORDER:
                    if k in saved[proto]:
                        anchor_params[proto][k] = float(saved[proto][k])
    with torch.no_grad():
        model.anchor_params[0:8].copy_(
            torch.tensor([anchor_params["fast"][k] for k in ANCHOR_ORDER])
        )
        model.anchor_params[8:16].copy_(
            torch.tensor([anchor_params["native"][k] for k in ANCHOR_ORDER])
        )
        model.anchor_params[16] = float(args.alpha_cap_early)
        model.anchor_params[17] = float(args.tau)

    critic = NeighborhoodCritic(46)
    aux_head = nn.Linear(HIDDEN, 3)
    opt_actor = torch.optim.AdamW(
        list(model.parameters()) + list(aux_head.parameters()), lr=args.lr_actor, weight_decay=1e-4
    )
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic)

    train_specs, val_specs = build_curriculum_specs()
    from tinytsc.world_health import load_health

    health = load_health(args.health)
    if health:
        train_specs = [s for s in train_specs if health.get(s.name, True)]
        val_specs = [s for s in val_specs if health.get(s.name, True)]
    if args.limit_train_worlds > 0:
        train_specs = train_specs[: args.limit_train_worlds]
    if args.limit_val_worlds > 0:
        val_specs = val_specs[: args.limit_val_worlds]
    val_scens = [ensure_scenario(s, sc_dir) for s in val_specs]
    val_topos = [scenario_topology(s) for s in val_scens]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]

    job_dir = out_dir / "jobs"

    def run_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return run_jobs_subprocess(
            jobs,
            job_dir=job_dir,
            workers=args.workers,
            budget_for=lambda j: float(
                j.get(
                    "budget_seconds",
                    max(60.0, float(j.get("sim_seconds", args.sim_seconds)) * 0.15),
                )
            ),
            in_process=args.in_process,
        )

    # ---------------- baseline cache on held-out synthetic val ----------------
    base_path = out_dir / "val_baseline.json"
    if base_path.exists():
        baseline = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        base_jobs = []
        for si, scen in enumerate(val_scens):
            for pname in protocols:
                base_jobs.append(
                    {
                        "job_id": f"val_{si}_{pname}",
                        "scenario_dir": scen["scenario_dir"],
                        "roadnet": scen["roadnet"],
                        "flow": scen["flow"],
                        "protocol": pname,
                        "rl_ids": [],
                        "bg": "adv_mp",
                        "sim_seconds": args.val_sim_seconds,
                        "collect": False,
                        "eval_p95": True,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                    }
                )
        results = run_jobs(base_jobs)
        baseline = {}
        for job, res in zip(base_jobs, results):
            baseline[job["job_id"]] = res["metrics"]
        base_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    def eval_val(tag: str) -> dict[str, float]:
        jobs = []
        for si, scen in enumerate(val_scens):
            for pname in protocols:
                jobs.append(
                    {
                        "job_id": f"val_{si}_{pname}",
                        "scenario_dir": scen["scenario_dir"],
                        "roadnet": scen["roadnet"],
                        "flow": scen["flow"],
                        "protocol": pname,
                        "rl_ids": val_topos[si]["ids"],
                        "bg": "adv_mp",
                        "state_dict": _state_dict_cpu(model),
                        "use_gru": use_gru,
                        "tau": None,
                        "sample": False,
                        "anchor_params": anchor_params,
                        "sim_seconds": args.val_sim_seconds,
                        "collect": False,
                        "eval_p95": True,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                        "budget_seconds": max(240.0, args.val_sim_seconds * 0.9),
                    }
                )
        results = run_jobs(jobs)
        by_id = {res["job_id"]: res for res in results}
        agg: dict[str, list[float]] = {}
        for job in jobs:
            if job["job_id"] not in by_id:
                continue
            res = by_id[job["job_id"]]
            base = baseline[job["job_id"]]
            pname = job["protocol"]
            for key in ("cf_att", "aql_per_inter", "spw", "p95_trip", "switches"):
                b = float(base.get(key, 0.0))
                a = float(res["metrics"].get(key, 0.0))
                ratio = a / b if b > 1e-9 else (1.0 if a <= 1e-9 else 2.0)
                agg.setdefault(f"val_{pname}_{key}", []).append(ratio)
        summary: dict[str, float] = {}
        for k, v in agg.items():
            summary[k] = float(np.mean(v))
        summary["val_fast_ratio"] = summary.get("val_fast_cf_att", float("nan"))
        summary["val_native_ratio"] = summary.get("val_native_cf_att", float("nan"))
        summary["tag"] = tag
        return summary

    def log(record: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ---------------- seeding the buffer with anchor teachers ----------------
    traj_dir = out_dir / "traj_cache"
    traj_dir.mkdir(parents=True, exist_ok=True)

    def build_episode_jobs(round_idx: int, seeding: bool = False) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        teacher_weights = [
            anchor_params,
            {
                "fast": {**anchor_params["fast"], "occ_brake": 2.0},
                "native": {**anchor_params["native"], "occ_brake": 2.0},
            },
            {
                "fast": {
                    **anchor_params["fast"],
                    "w_out": max(0.65, anchor_params["fast"]["w_out"] * 1.5),
                },
                "native": {
                    **anchor_params["native"],
                    "w_out": max(0.65, anchor_params["native"]["w_out"] * 1.5),
                },
            },
        ]
        n_total = args.n_fast + args.n_native
        for k in range(n_total):
            pname = (
                "fast"
                if (k % 2 == 0 and "fast" in protocols) or "native" not in protocols
                else "native"
            )
            if pname not in protocols:
                pname = protocols[0]
            seed_off = round_idx * 977 + k * 31
            spec = replace(
                train_specs[(round_idx * 5 + k) % len(train_specs)],
                seed=train_specs[(round_idx * 5 + k) % len(train_specs)].seed + seed_off,
                name=f"{train_specs[(round_idx * 5 + k) % len(train_specs)].name}_r{round_idx}_{k}",
            )
            scen = ensure_scenario(spec, sc_dir)
            topo = scenario_topology(scen)
            regime = str(rng.choice(["all", "subset", "single"], p=[0.4, 0.4, 0.2]))
            rl_ids = choose_rl_ids(topo, regime, rng)
            bg_kind = str(rng.choice(["adv_mp", "fixed"], p=[0.5, 0.5]))
            fov_dr = round_idx >= args.fov_start_round
            job: dict[str, Any] = {
                "job_id": f"r{round_idx}_{k}",
                "scenario_dir": scen["scenario_dir"],
                "roadnet": scen["roadnet"],
                "flow": scen["flow"],
                "protocol": pname,
                "rl_ids": rl_ids,
                "regime": regime,
                "bg": bg_kind,
                "anchor_params": anchor_params,
                "sim_seconds": args.sim_seconds,
                "collect": True,
                "eval_p95": False,
                "seed": int(rng.integers(0, 10_000)),
                "fixed_green_seconds": 30,
                "save_dir": str(traj_dir),
                "fov_in": float(rng.uniform(65.0, 167.0)) if fov_dr else 167.0,
                "fov_out": float(rng.uniform(35.0, 167.0)) if fov_dr else 167.0,
            }
            if seeding:
                job["teacher"] = teacher_weights[k % len(teacher_weights)]
            else:
                job["state_dict"] = _state_dict_cpu(model)
                job["use_gru"] = use_gru
                tau_roll = max(1.2, 2.5 * (0.97**round_idx))
                job["tau"] = tau_roll
                job["sample"] = True
            jobs.append(job)
        return jobs

    buffers = {"fast": ReplayBuffer(120_000), "native": ReplayBuffer(120_000)}
    t0 = time.time()

    if args.seed_rounds > 0:
        for sr in range(args.seed_rounds):
            jobs = build_episode_jobs(0, seeding=True)
            results = run_jobs(jobs)
            n_added = 0
            for res in results:
                for traj in load_trajectories(res):
                    buffers[traj.protocol].add(traj)
                    n_added += traj.length
            log({"round": -1, "event": "seed", "added": n_added, "elapsed": time.time() - t0})
            print(
                f"[seed {sr}] added={n_added} fast={len(buffers['fast'])} native={len(buffers['native'])}",
                flush=True,
            )

    if args.critic_warmup_steps > 0 and (len(buffers["fast"]) + len(buffers["native"])) > 0:
        for _ in range(args.critic_warmup_steps):
            batch = stratified_batch(buffers, protocols, rng, args.batch_size, args.seq_len)
            _, hidden_seq, _ = forward_sequence(model, batch)
            cx = critic_input(hidden_seq, batch)
            opt_critic.zero_grad()
            loss_v, _ = critic_loss(critic, cx.detach(), batch["returns"], batch["mask"])
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_critic.step()
        batch = stratified_batch(buffers, protocols, rng, args.batch_size, args.seq_len)
        with torch.no_grad():
            _, hidden_seq, _ = forward_sequence(model, batch)
            _, r2_warm = critic_loss(
                critic, critic_input(hidden_seq, batch), batch["returns"], batch["mask"]
            )
        print(
            f"[warmup] critic steps={args.critic_warmup_steps} r2={float(r2_warm):.3f}", flush=True
        )

    best_val = float("inf")
    history: list[dict[str, Any]] = []

    for rnd in range(1, args.rounds + 1):
        t_round = time.time()
        jobs = build_episode_jobs(rnd, seeding=False)
        results = run_jobs(jobs)
        n_added = 0
        ep_metrics = [res["metrics"] for res in results]
        for res in results:
            for traj in load_trajectories(res):
                buffers[traj.protocol].add(traj)
                n_added += traj.length
        t_collect = time.time() - t_round

        alpha_cap = args.alpha_cap_early if rnd <= 15 else args.alpha_cap_late
        lambda_kl = args.lambda_kl if rnd <= args.kl_decay_round else args.lambda_kl_late
        with torch.no_grad():
            model.anchor_params[16] = alpha_cap

        step_stats: dict[str, float] = {}
        for _ in range(args.steps_per_round):
            batch = stratified_batch(buffers, protocols, rng, args.batch_size, args.seq_len)
            opt_critic.zero_grad()
            logits, hidden_seq, _ = forward_sequence(model, batch)
            cx = critic_input(hidden_seq, batch)
            loss_v, r2 = critic_loss(critic, cx.detach(), batch["returns"], batch["mask"])
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_critic.step()
            for _extra in range(max(0, args.critic_steps_per_actor - 1)):
                batch_v = stratified_batch(buffers, protocols, rng, args.batch_size, args.seq_len)
                with torch.no_grad():
                    _, hidden_v, _ = forward_sequence(model, batch_v)
                    cx_v = critic_input(hidden_v, batch_v)
                opt_critic.zero_grad()
                loss_v2, _ = critic_loss(critic, cx_v, batch_v["returns"], batch_v["mask"])
                loss_v2.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_critic.step()

            with torch.no_grad():
                v = critic(cx.detach())
                adv = batch["returns"] - v
                valid = batch["mask"]
                beta = max(0.3, float(adv[valid].std())) if valid.any() else 1.0

            opt_actor.zero_grad()
            loss_a, stats = actor_loss(
                logits,
                hidden_seq,
                batch,
                adv.detach(),
                tau=float(model.anchor_params[17].item()),
                beta=beta,
                lambda_kl=lambda_kl,
                aux_head=aux_head if use_gru else None,
            )
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(aux_head.parameters()), 0.5
            )
            opt_actor.step()
            with torch.no_grad():
                for base in (0, 8):
                    model.anchor_params[base] = model.anchor_params[base].clamp_min(0.2)
                    model.anchor_params[base + 1] = model.anchor_params[base + 1].clamp_min(0.65)
                model.anchor_params[16] = model.anchor_params[16].clamp(0.0, alpha_cap)
                model.anchor_params[17] = model.anchor_params[17].clamp(1.0, 4.0)
            for k, v in stats.items():
                step_stats.setdefault(k, []).append(v)  # type: ignore[arg-type]
            step_stats.setdefault("r2", []).append(float(r2))  # type: ignore[arg-type]

        rec: dict[str, Any] = {
            "round": rnd,
            "added": n_added,
            "collect_s": round(t_collect, 2),
            "round_s": round(time.time() - t_round, 2),
            "buf_fast": len(buffers["fast"]),
            "buf_native": len(buffers["native"]),
            "cf_att_mean": float(np.mean([m["cf_att"] for m in ep_metrics])),
            "aql_mean": float(np.mean([m["aql_per_inter"] for m in ep_metrics])),
            "spw_mean": float(np.mean([m["spw"] for m in ep_metrics])),
            "alpha": float(model.anchor_params[16].detach().item()),
        }
        for k, vals in step_stats.items():
            rec[k] = float(np.mean(vals))  # type: ignore[arg-type]
        print(
            f"[rnd {rnd:3d}] added={n_added} collect={t_collect:.1f}s total={rec['round_s']:.1f}s "
            f"aql={rec['aql_mean']:.2f} att={rec['cf_att_mean']:.1f} r2={rec.get('r2', 0):.2f}",
            flush=True,
        )

        if rnd % args.val_every == 0 or rnd == args.rounds:
            val = eval_val(f"r{rnd}")
            rec.update(val)
            print(
                f"[val {rnd:3d}] fast_ratio={val.get('val_fast_ratio', float('nan')):.4f} "
                f"native_ratio={val.get('val_native_ratio', float('nan')):.4f} "
                f"spw={val.get('val_fast_spw', float('nan')):.3f} p95={val.get('val_fast_p95_trip', float('nan')):.3f} "
                f"sw={val.get('val_fast_switches', float('nan')):.3f}",
                flush=True,
            )
            dual = float(
                np.nanmean([val.get("val_fast_ratio", np.nan), val.get("val_native_ratio", np.nan)])
            )
            rec["val_dual_ratio"] = dual
            if dual < best_val:
                best_val = dual
                ckpt = {
                    "arch": args.arch,
                    "state_dict": _state_dict_cpu(model),
                    "anchor_params": {
                        "fast": {
                            k: float(model.anchor_params[i].detach().item())
                            for i, k in enumerate(ANCHOR_ORDER)
                        },
                        "native": {
                            k: float(model.anchor_params[8 + i].detach().item())
                            for i, k in enumerate(ANCHOR_ORDER)
                        },
                    },
                    "alpha_res": float(model.anchor_params[16].detach().item()),
                    "tau": float(model.anchor_params[17].detach().item()),
                    "round": rnd,
                    "val": val,
                    "args": vars(args),
                }
                torch.save(ckpt, out_dir / "best.pt")
                rec["saved_best"] = True
        if rnd % args.val_every == 0 or rnd == args.rounds:
            torch.save(
                {
                    "arch": args.arch,
                    "state_dict": _state_dict_cpu(model),
                    "anchor_params": {
                        "fast": {
                            k: float(model.anchor_params[i].detach().item())
                            for i, k in enumerate(ANCHOR_ORDER)
                        },
                        "native": {
                            k: float(model.anchor_params[8 + i].detach().item())
                            for i, k in enumerate(ANCHOR_ORDER)
                        },
                    },
                    "round": rnd,
                    "val": rec.get("val_fast_ratio"),
                },
                out_dir / "last.pt",
            )
        history.append(rec)
        log(rec)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {
        "out": str(out_dir),
        "arch": args.arch,
        "critic": args.critic,
        "best_val_dual_ratio": best_val,
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE best_val_dual_ratio={best_val:.4f} elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
