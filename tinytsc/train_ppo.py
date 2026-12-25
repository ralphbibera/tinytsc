"""Semi-MDP clipped CTDE-PPO trainer for the two-head TinyTSC-ResSet.

Usage:
  python -m tinytsc.train_ppo --arch resset_full --rounds 30 --seed 0 \
      --out experiments/runs/ppo_stage2_s0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from tinytsc.anchor import ANCHOR_ADVMP, ANCHOR_ORDER  # noqa: E402
from tinytsc.awr import (  # noqa: E402
    BufferItem,
    collate_sequences,
    critic_input,
    forward_sequence,
    gae_advantages,
    time_scaled_gamma,
)
from tinytsc.jobs import run_jobs_subprocess  # noqa: E402
from tinytsc.models.resset import HIDDEN, NeighborhoodCritic, TinyTSCResSet  # noqa: E402
from tinytsc.policy import policy_logits  # noqa: E402
from tinytsc.synth import build_curriculum_specs  # noqa: E402
from tinytsc.train_awr import (  # noqa: E402
    _state_dict_cpu,
    choose_rl_ids,
    ensure_scenario,
    load_trajectories,
    scenario_topology,
)
from tinytsc.world_health import load_health  # noqa: E402


def compute_raw_gae(
    rewards: np.ndarray, values: np.ndarray, dt: float, lam: float = 0.92
) -> np.ndarray:
    """Semi-MDP GAE strictly in raw reward units (no mean shift inside Bellman)."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    gammas = np.full(rewards.shape[0], time_scaled_gamma(dt), dtype=np.float64)
    return gae_advantages(rewards, values, gammas, lam=lam)


def standardize_advantages(raw_adv: np.ndarray, protocols: Sequence[str]) -> np.ndarray:
    """Per-protocol zero-mean / unit-std standardisation of raw GAE advantages."""
    adv = np.array(raw_adv, dtype=np.float64, copy=True)
    protos = np.asarray(protocols)
    for name in np.unique(protos):
        sel = protos == name
        mu = float(adv[sel].mean())
        sd = float(adv[sel].std()) + 1e-6
        adv[sel] = (adv[sel] - mu) / sd
    return adv


def kl_anchor_coef(
    round_idx: int, start: float = 0.02, end: float = 0.005, decay_rounds: int = 20
) -> float:
    """Linear KL-anchor coefficient schedule: ``start`` at round 1 -> ``end``."""
    if decay_rounds <= 1:
        return float(end)
    frac = min(1.0, max(0.0, (round_idx - 1) / (decay_rounds - 1)))
    return float(start + (end - start) * frac)


def ppo_policy_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    clip: float = 0.15,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped PPO surrogate loss with approx-KL and clip-fraction diagnostics."""
    log_ratio = logp_new - logp_old
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    surrogate = torch.minimum(unclipped, clipped)
    if mask is None:
        loss = -surrogate.mean()
        approx_kl = (logp_old - logp_new).mean()
        clip_frac = ((ratio - 1.0).abs() > clip).to(ratio.dtype).mean()
        ratio_mean = ratio.mean()
    else:
        m = mask.to(ratio.dtype)
        n = m.sum().clamp_min(1.0)
        loss = -(surrogate * m).sum() / n
        approx_kl = ((logp_old - logp_new) * m).sum() / n
        clip_frac = ((((ratio - 1.0).abs() > clip).to(ratio.dtype)) * m).sum() / n
        ratio_mean = (ratio * m).sum() / n
    return loss, {
        "approx_kl": float(approx_kl.detach()),
        "clip_frac": float(clip_frac.detach()),
        "ratio_mean": float(ratio_mean.detach()),
    }


def _clamp_anchor_params(model: TinyTSCResSet) -> None:
    with torch.no_grad():
        for base in (0, 8):
            model.anchor_params[base] = model.anchor_params[base].clamp_min(0.2)
            model.anchor_params[base + 1] = model.anchor_params[base + 1].clamp_min(0.65)
        model.anchor_params[16] = model.anchor_params[16].clamp(0.0, 0.75)
        model.anchor_params[17] = model.anchor_params[17].clamp(0.1, 4.0)
        if model.two_head:
            model.anchor_params[18] = model.anchor_params[18].clamp(0.0, 0.75)


def _prepare_windows(
    trajs: Sequence[Any], seq_len: int
) -> tuple[list[BufferItem], list[tuple[BufferItem, int, int]], list[int]]:
    items: list[BufferItem] = []
    windows: list[tuple[BufferItem, int, int]] = []
    traj_of_window: list[int] = []
    for ti, traj in enumerate(trajs):
        n = int(traj.length)
        if n <= 0:
            continue
        item = BufferItem(traj=traj, returns=np.zeros(n, dtype=np.float32), protocol=traj.protocol)
        items.append(item)
        for s in range(0, n, seq_len):
            windows.append((item, s, min(n, s + seq_len)))
            traj_of_window.append(ti)
    return items, windows, traj_of_window


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resset_full", "resset_nogru"], default="resset_full")
    ap.add_argument("--protocols", default="fast,native")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/runs/ppo_dev")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-fast", type=int, default=8)
    ap.add_argument("--n-native", type=int, default=8)
    ap.add_argument("--sim-seconds", type=int, default=1200)
    ap.add_argument("--val-sim-seconds", type=int, default=1200)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--ent-coef", type=float, default=0.008)
    ap.add_argument("--kl-coef-start", type=float, default=0.02)
    ap.add_argument("--kl-coef-end", type=float, default=0.005)
    ap.add_argument("--kl-decay-rounds", type=int, default=20)
    ap.add_argument("--aux-coef", type=float, default=0.15)
    ap.add_argument("--lr-actor", type=float, default=3e-4)
    ap.add_argument("--lr-critic", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--lam", type=float, default=0.92)
    ap.add_argument("--anchor", default="", help="JSON file with 8 anchor physics weights")
    ap.add_argument("--resume", default="", help="two-head PPO checkpoint to warm-start from")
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
    model = TinyTSCResSet(use_gru=use_gru, two_head=True)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        saved = ckpt.get("anchor_params", {})
        if isinstance(saved, dict) and "fast" in saved and "native" in saved:
            for proto in ("fast", "native"):
                for k in ANCHOR_ORDER:
                    if k in saved[proto]:
                        anchor_params[proto][k] = float(saved[proto][k])
    if not args.resume:
        with torch.no_grad():
            model.anchor_params[0:8].copy_(
                torch.tensor([anchor_params["fast"][k] for k in ANCHOR_ORDER])
            )
            model.anchor_params[8:16].copy_(
                torch.tensor([anchor_params["native"][k] for k in ANCHOR_ORDER])
            )
            model.anchor_params[16] = 0.25
            model.anchor_params[17] = 0.35
            model.anchor_params[18] = 0.35

    critic = NeighborhoodCritic(46)
    aux_head = nn.Linear(HIDDEN, 3)
    actor_params = list(model.parameters()) + list(aux_head.parameters())
    opt_actor = torch.optim.AdamW(actor_params, lr=args.lr_actor, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic)

    train_specs, val_specs = build_curriculum_specs()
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
        for job, res in zip(base_jobs, results, strict=True):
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
                        "two_head": True,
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
        summary["tag"] = tag  # type: ignore[assignment]
        return summary

    def log(record: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    traj_dir = out_dir / "traj_cache"
    traj_dir.mkdir(parents=True, exist_ok=True)

    def build_episode_jobs(round_idx: int) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        n_total = args.n_fast + args.n_native
        for k in range(n_total):
            if (k % 2 == 0 and "fast" in protocols) or "native" not in protocols:
                pname = "fast"
            else:
                pname = "native"
            if pname not in protocols:
                pname = protocols[0]
            base_spec = train_specs[(round_idx * n_total + k) % len(train_specs)]
            spec = replace(
                base_spec,
                seed=base_spec.seed + round_idx * 977 + k * 31,
                name=f"{base_spec.name}_r{round_idx}_{k}",
            )
            scen = ensure_scenario(spec, sc_dir)
            topo = scenario_topology(scen)
            regime = str(rng.choice(["all", "subset", "single"], p=[0.4, 0.4, 0.2]))
            rl_ids = choose_rl_ids(topo, regime, rng)
            bg_kind = str(rng.choice(["adv_mp", "fixed"], p=[0.5, 0.5]))
            jobs.append(
                {
                    "job_id": f"r{round_idx}_{k}",
                    "scenario_dir": scen["scenario_dir"],
                    "roadnet": scen["roadnet"],
                    "flow": scen["flow"],
                    "protocol": pname,
                    "rl_ids": rl_ids,
                    "regime": regime,
                    "bg": bg_kind,
                    "anchor_params": anchor_params,
                    "state_dict": _state_dict_cpu(model),
                    "use_gru": use_gru,
                    "two_head": True,
                    "tau": None,
                    "sample": True,
                    "sim_seconds": args.sim_seconds,
                    "collect": True,
                    "eval_p95": False,
                    "seed": int(rng.integers(0, 10_000)),
                    "fixed_green_seconds": 30,
                    "save_dir": str(traj_dir),
                    "fov_in": 167.0,
                    "fov_out": 167.0,
                    "reward_kind": "flow",
                }
            )
        return jobs

    t0 = time.time()
    best_val = float("inf")
    history: list[dict[str, Any]] = []

    for rnd in range(1, args.rounds + 1):
        t_round = time.time()
        kl_coef = kl_anchor_coef(rnd, args.kl_coef_start, args.kl_coef_end, args.kl_decay_rounds)
        tau = float(model.anchor_params[17].detach().item())

        jobs = build_episode_jobs(rnd)
        results = run_jobs(jobs)
        trajs: list[Any] = []
        for res in results:
            trajs.extend(load_trajectories(res))
        t_collect = time.time() - t_round
        ep_metrics = [res["metrics"] for res in results]

        items, windows, traj_of_window = _prepare_windows(trajs, args.seq_len)
        if not windows:
            raise RuntimeError("no PPO transitions collected")

        # ---- frozen-policy pass: old log-probs and raw critic values ----
        old_logp_win: list[np.ndarray] = [np.zeros(0)] * len(windows)
        old_value_win: list[np.ndarray] = [np.zeros(0)] * len(windows)
        eval_chunk = max(args.batch_size, 64)
        with torch.no_grad():
            model.eval()
            for s in range(0, len(windows), eval_chunk):
                sub = windows[s : s + eval_chunk]
                batch = collate_sequences(
                    items, rng, seq_len=args.seq_len, windows=sub, normalize_returns=False
                )
                logits, hidden_seq, _ = forward_sequence(model, batch)
                logits = policy_logits(logits, batch["anchor"], tau, True)
                log_pi = F.log_softmax(logits, dim=-1)
                actions = batch["actions"].clamp(0, logits.shape[-1] - 1)
                logp = log_pi.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                values = critic(critic_input(hidden_seq, batch))
                mask = batch["mask"]
                for row in range(len(sub)):
                    n = int(mask[row].sum().item())
                    old_logp_win[s + row] = logp[row, :n].numpy().copy()
                    old_value_win[s + row] = values[row, :n].numpy().copy()
            model.train()

        # ---- raw-unit GAE per trajectory, then per-protocol standardisation ----
        traj_windows: dict[int, list[int]] = {}
        for wi, ti in enumerate(traj_of_window):
            traj_windows.setdefault(ti, []).append(wi)
        traj_old_logp: dict[int, np.ndarray] = {}
        traj_adv_raw: dict[int, np.ndarray] = {}
        traj_returns: dict[int, np.ndarray] = {}
        all_adv: list[np.ndarray] = []
        all_proto: list[np.ndarray] = []
        for ti, traj in enumerate(trajs):
            n = int(traj.length)
            if n <= 0:
                continue
            values = np.zeros(n, dtype=np.float64)
            old_logp = np.zeros(n, dtype=np.float64)
            for wi in traj_windows.get(ti, []):
                _, s0, e0 = windows[wi]
                values[s0:e0] = old_value_win[wi]
                old_logp[s0:e0] = old_logp_win[wi]
            adv_raw = compute_raw_gae(traj.rewards, values, float(traj.dt), lam=args.lam)
            traj_old_logp[ti] = old_logp
            traj_adv_raw[ti] = adv_raw
            traj_returns[ti] = adv_raw + values
            all_adv.append(adv_raw)
            all_proto.append(np.full(n, traj.protocol, dtype=object))
        if not all_adv:
            raise RuntimeError("no PPO transitions collected")
        adv_std_flat = standardize_advantages(
            np.concatenate(all_adv), np.concatenate(all_proto).tolist()
        )
        traj_adv_std: dict[int, np.ndarray] = {}
        cursor = 0
        for ti, traj in enumerate(trajs):
            n = int(traj.length)
            if n <= 0:
                continue
            traj_adv_std[ti] = adv_std_flat[cursor : cursor + n]
            cursor += n

        old_logp_w = [
            torch.from_numpy(traj_old_logp[traj_of_window[wi]][windows[wi][1] : windows[wi][2]])
            for wi in range(len(windows))
        ]
        adv_w = [
            torch.from_numpy(
                traj_adv_std[traj_of_window[wi]][windows[wi][1] : windows[wi][2]].astype(np.float32)
            )
            for wi in range(len(windows))
        ]
        ret_w = [
            torch.from_numpy(
                traj_returns[traj_of_window[wi]][windows[wi][1] : windows[wi][2]].astype(np.float32)
            )
            for wi in range(len(windows))
        ]
        adv_raw_w = [
            torch.from_numpy(
                traj_adv_raw[traj_of_window[wi]][windows[wi][1] : windows[wi][2]].astype(np.float32)
            )
            for wi in range(len(windows))
        ]

        # ---- PPO epochs ----
        epoch_stats: list[dict[str, float]] = []
        epochs_run = 0
        for _epoch in range(args.ppo_epochs):
            epochs_run += 1
            order = rng.permutation(len(windows))
            sums: dict[str, float] = {}
            count = 0
            with torch.no_grad():
                tau = float(model.anchor_params[17].detach().item())
            for s in range(0, len(order), args.batch_size):
                idx = [int(i) for i in order[s : s + args.batch_size]]
                batch = collate_sequences(
                    items,
                    rng,
                    seq_len=args.seq_len,
                    windows=[windows[i] for i in idx],
                    normalize_returns=False,
                )
                b = len(idx)
                t_max = int(batch["actions"].shape[1])
                old_lp = torch.zeros(b, t_max, dtype=torch.float32)
                adv = torch.zeros(b, t_max, dtype=torch.float32)
                adv_raw_t = torch.zeros(b, t_max, dtype=torch.float32)
                ret = torch.zeros(b, t_max, dtype=torch.float32)
                for row, wi in enumerate(idx):
                    L = int(old_logp_w[wi].shape[0])
                    old_lp[row, :L] = old_logp_w[wi]
                    adv[row, :L] = adv_w[wi]
                    adv_raw_t[row, :L] = adv_raw_w[wi]
                    ret[row, :L] = ret_w[wi]

                logits, hidden_seq, _ = forward_sequence(model, batch)
                logits = policy_logits(logits, batch["anchor"], tau, True)
                log_pi = F.log_softmax(logits, dim=-1)
                actions = batch["actions"].clamp(0, logits.shape[-1] - 1)
                logp_new = log_pi.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                mask = batch["mask"]
                n_valid = mask.sum().clamp_min(1).to(logp_new.dtype)

                loss_pi, pstats = ppo_policy_loss(logp_new, old_lp, adv, clip=args.clip, mask=mask)
                probs = log_pi.exp()
                entropy = -(probs * log_pi).sum(dim=-1)
                loss_ent = (entropy * mask).sum() / n_valid

                anchor_logits = policy_logits(batch["anchor"], batch["anchor"], tau, True)
                anchor_log_pi = F.log_softmax(anchor_logits, dim=-1)
                kl_anchor = (probs * (log_pi - anchor_log_pi)).sum(dim=-1)
                loss_kl = (kl_anchor * mask).sum() / n_valid

                cx = critic_input(hidden_seq.detach(), batch)
                value = critic(cx)
                diff = (value - ret) * mask.to(value.dtype)
                loss_v = (
                    F.huber_loss(diff, torch.zeros_like(diff), delta=1.0, reduction="sum") / n_valid
                )

                pred = aux_head(hidden_seq.mean(dim=2))
                aux_err = ((pred - batch["next_targets"]) ** 2).mean(dim=-1)
                loss_aux = (aux_err * mask).sum() / n_valid

                loss = (
                    loss_pi
                    + kl_coef * loss_kl
                    - args.ent_coef * loss_ent
                    + args.aux_coef * loss_aux
                )

                opt_actor.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, args.grad_clip)
                opt_actor.step()
                _clamp_anchor_params(model)

                opt_critic.zero_grad()
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), args.grad_clip)
                opt_critic.step()

                batch_stats = {
                    "loss_pi": float(loss_pi.detach()),
                    "loss_v": float(loss_v.detach()),
                    "loss_aux": float(loss_aux.detach()),
                    "kl_anchor": float(loss_kl.detach()),
                    "entropy": float(loss_ent.detach()),
                    "approx_kl": pstats["approx_kl"],
                    "clip_frac": pstats["clip_frac"],
                    "ratio_mean": pstats["ratio_mean"],
                    "adv_raw_std": (
                        float(adv_raw_t[mask].std().item()) if int(mask.sum().item()) > 1 else 0.0
                    ),
                }
                for k, v in batch_stats.items():
                    sums[k] = sums.get(k, 0.0) + v
                count += 1
            estats = {k: v / max(1, count) for k, v in sums.items()}
            epoch_stats.append(estats)
            if estats["approx_kl"] > args.target_kl:
                break

        rec: dict[str, Any] = {
            "round": rnd,
            "added": int(sum(int(t.length) for t in trajs)),
            "windows": len(windows),
            "collect_s": round(t_collect, 2),
            "round_s": round(time.time() - t_round, 2),
            "epochs_run": epochs_run,
            "kl_coef": kl_coef,
            "tau": tau,
            "alpha_phase": float(model.anchor_params[16].detach().item()),
            "alpha_gate": float(model.anchor_params[18].detach().item()),
            "cf_att_mean": float(np.mean([m["cf_att"] for m in ep_metrics])),
            "aql_mean": float(np.mean([m["aql_per_inter"] for m in ep_metrics])),
            "spw_mean": float(np.mean([m["spw"] for m in ep_metrics])),
        }
        if epoch_stats:
            for k in epoch_stats[0]:
                rec[k] = float(np.mean([e[k] for e in epoch_stats]))
        print(
            f"[rnd {rnd:3d}] added={rec['added']} windows={len(windows)} "
            f"collect={t_collect:.1f}s total={rec['round_s']:.1f}s "
            f"att={rec['cf_att_mean']:.1f} aql={rec['aql_mean']:.2f} "
            f"kl={rec.get('approx_kl', 0):.4f} clip={rec.get('clip_frac', 0):.3f} "
            f"epochs={epochs_run}",
            flush=True,
        )

        if rnd % args.val_every == 0 or rnd == args.rounds:
            val = eval_val(f"r{rnd}")
            rec.update(val)
            print(
                f"[val {rnd:3d}] fast_ratio={val.get('val_fast_ratio', float('nan')):.4f} "
                f"native_ratio={val.get('val_native_ratio', float('nan')):.4f} "
                f"spw={val.get('val_fast_spw', float('nan')):.3f} "
                f"sw={val.get('val_fast_switches', float('nan')):.3f}",
                flush=True,
            )
            dual = float(
                np.nanmean([val.get("val_fast_ratio", np.nan), val.get("val_native_ratio", np.nan)])
            )
            rec["val_dual_ratio"] = dual
            ckpt = {
                "arch": args.arch,
                "two_head": True,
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
                "alpha_phase": float(model.anchor_params[16].detach().item()),
                "tau": float(model.anchor_params[17].detach().item()),
                "alpha_gate": float(model.anchor_params[18].detach().item()),
                "round": rnd,
                "val": val,
                "args": vars(args),
            }
            torch.save(ckpt, out_dir / "last.pt")
            if dual < best_val:
                best_val = dual
                torch.save(ckpt, out_dir / "best.pt")
                rec["saved_best"] = True
        history.append(rec)
        log(rec)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {
        "out": str(out_dir),
        "arch": args.arch,
        "two_head": True,
        "best_val_dual_ratio": best_val,
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE best_val_dual_ratio={best_val:.4f} elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
