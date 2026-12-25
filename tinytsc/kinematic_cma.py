"""Per-protocol CRN sep-CMA-ES over the 22 kinematic scorer parameters (44 total).

Usage:
  python -m tinytsc.kinematic_cma --protocol fast --iters 20 --pop 16 --sim-seconds 600 \
      --workers 7 --out experiments/runs/kin_cma_fast
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from tinytsc.job_runner import ensure_scenario, scenario_topology
from tinytsc.jobs import run_jobs_subprocess
from tinytsc.kinematic import (
    KINEMATIC_ADVMP,
    KINEMATIC_ADVMP_V2,
    bounds_for,
    clip_params,
    dict_from_theta,
    theta_from_dict,
)
from tinytsc.synth import (
    build_curriculum_specs,
    build_extended_eval_specs,
    build_fast_v3_specs,
)
from tinytsc.world_health import load_health


class SepCMA:
    """Diagonal-covariance CMA-ES with antithetic (mirrored) sampling."""

    def __init__(self, mean: np.ndarray, sigma: float, pop: int = 16, seed: int = 0) -> None:
        self.n = int(mean.shape[0])
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.sigma = float(sigma)
        self.pop = max(4, int(pop))
        self.rng = np.random.default_rng(seed)
        self.mu = self.pop // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mu_eff = 1.0 / float((self.weights**2).sum())
        n = self.n
        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.c = np.ones(n, dtype=np.float64)
        self.p_sigma = np.zeros(n, dtype=np.float64)
        self.p_c = np.zeros(n, dtype=np.float64)
        self.gen = 0

    def ask(self) -> np.ndarray:
        half = self.pop // 2
        z = self.rng.standard_normal((half, self.n))
        z = np.vstack([z, -z])
        y = z * np.sqrt(self.c)[None, :]
        x = self.mean[None, :] + self.sigma * y
        self._last_z = z
        self._last_y = y
        return x

    def tell(self, xs: np.ndarray, fs: np.ndarray) -> None:
        self.gen += 1
        order = np.argsort(fs)[: self.mu]
        y_w = (self.weights[:, None] * self._last_y[order]).sum(axis=0)
        z_w = (self.weights[:, None] * self._last_z[order]).sum(axis=0)

        self.p_sigma = (1.0 - self.cs) * self.p_sigma + np.sqrt(
            self.cs * (2.0 - self.cs) * self.mu_eff
        ) * z_w
        self.p_c = (1.0 - self.cc) * self.p_c + np.sqrt(
            self.cc * (2.0 - self.cc) * self.mu_eff
        ) * y_w

        self.mean = self.mean + self.sigma * y_w
        ps_norm = float(np.linalg.norm(self.p_sigma))
        self.sigma = self.sigma * float(
            np.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        )
        self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))

        denom = np.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen))
        h_sigma = (
            1.0 if ps_norm / max(denom, 1e-12) < (1.4 + 2.0 / (self.n + 1.0)) * self.chi_n else 0.0
        )

        y_best = self._last_y[order]
        diag_mu = (self.weights[:, None] * (y_best**2)).sum(axis=0)
        self.c = (
            (1.0 - self.c1 - self.cmu) * self.c
            + self.c1 * (self.p_c**2 + (1.0 - h_sigma) * self.cc * (2.0 - self.cc) * self.c)
            + self.cmu * diag_mu
        )
        self.c = np.maximum(self.c, 1e-8)

    def state(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "sigma": self.sigma,
            "c": self.c.tolist(),
            "p_sigma": self.p_sigma.tolist(),
            "p_c": self.p_c.tolist(),
            "gen": self.gen,
            "rng": self.rng.bit_generator.state,
        }

    def load_state(self, st: dict[str, Any]) -> None:
        self.mean = np.asarray(st["mean"], dtype=np.float64)
        self.sigma = float(st["sigma"])
        self.c = np.asarray(st["c"], dtype=np.float64)
        self.p_sigma = np.asarray(st["p_sigma"], dtype=np.float64)
        self.p_c = np.asarray(st["p_c"], dtype=np.float64)
        self.gen = int(st["gen"])
        if "rng" in st:
            self.rng.bit_generator.state = st["rng"]


def paired_summary(
    worlds: list[dict[str, Any]], base: dict[str, Any], results: dict[str, Any], tag: str
) -> dict[str, Any]:
    ratios, sw_ratios, sw_rates, t_greens = [], [], [], []
    cand_spw_sum, base_spw_sum = 0.0, 0.0
    sym_ratios, asym_ratios = [], []
    per_world: dict[str, float] = {}
    for w in worlds:
        wid = w["name"]
        r = results.get(f"{tag}__{wid}" if tag else wid)
        b = base.get(wid)
        if r is None or b is None:
            continue
        m = r["metrics"]
        ratio = float(m["cf_att"]) / max(1e-9, float(b["cf_att"]))
        ratios.append(ratio)
        per_world[wid] = round(ratio, 6)
        if w.get("is_asym") is True:
            asym_ratios.append(ratio)
        elif w.get("is_asym") is False:
            sym_ratios.append(ratio)
        cand_spw_sum += float(m["spw"])
        base_spw_sum += float(b["spw"])
        sw_ratios.append(float(m["switches"]) / max(1.0, float(b["switches"])))
        if "sw_per_node_min" in m:
            sw_rates.append(float(m["sw_per_node_min"]))
        if "t_green_mean" in m:
            t_greens.append(float(m["t_green_mean"]))
    n_expected = len(worlds)
    if not ratios:
        return {
            "mean": float("inf"),
            "geom_mean": float("inf"),
            "median": float("inf"),
            "worst": float("inf"),
            "win_rate": 0.0,
            "se": float("nan"),
            "sym_mean": float("nan"),
            "asym_mean": float("nan"),
            "spw_ratio": float("nan"),
            "sw_ratio": float("nan"),
            "sw_per_node_min": float("nan"),
            "t_green_mean": float("nan"),
            "n": 0.0,
            "n_expected": float(n_expected),
            "per_world": {},
        }
    arr = np.asarray(ratios, dtype=np.float64)
    se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    spw_ratio = cand_spw_sum / max(10.0, base_spw_sum)
    return {
        "mean": float(arr.mean()),
        "geom_mean": float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9))))),
        "median": float(np.median(arr)),
        "worst": float(arr.max()),
        "win_rate": float(np.mean(arr < 1.0)),
        "se": se,
        "sym_mean": float(np.mean(sym_ratios)) if sym_ratios else float("nan"),
        "asym_mean": float(np.mean(asym_ratios)) if asym_ratios else float("nan"),
        "spw_ratio": float(spw_ratio),
        "sw_ratio": float(np.mean(sw_ratios)),
        "sw_per_node_min": float(np.mean(sw_rates)) if sw_rates else float("nan"),
        "t_green_mean": float(np.mean(t_greens)) if t_greens else float("nan"),
        "n": float(len(arr)),
        "n_expected": float(n_expected),
        "per_world": per_world,
    }


def objective_from_summary(summ: dict[str, Any], sw_weight: float = 0.0) -> float:
    """Legacy ES objective: mean AWT ratio plus opt-in penalties for spw/sw gates."""
    if "n_expected" in summ and summ.get("n", 0) < summ["n_expected"]:
        return 1e6 + float(summ["n_expected"] - summ.get("n", 0))
    spw_pen = 0.5 * max(0.0, float(summ["spw_ratio"]) - 1.03)
    sw_pen = float(sw_weight) * max(0.0, float(summ["sw_ratio"]) - 1.15)
    return float(summ["mean"]) + spw_pen + sw_pen


def robust_objective_from_summary(
    summ: dict[str, Any],
    protocol: str,
    *,
    sw_rate_cap: float = 2.40,
    sw_rate_weight: float = 0.15,
    reg_weight: float = 0.35,
) -> float:
    """Robust ES objective: geometric mean + regression guard + physical switch cap.

    Rejects incomplete evaluations (watchdog drops) with >= 1e6 penalty so CMA-ES
    can never exploit deadlocking a hard world.
    """
    n_exp = float(summ.get("n_expected", summ.get("n", 0)))
    n_got = float(summ.get("n", 0))
    if n_got < n_exp or n_got <= 0:
        return 1e6 + max(1.0, n_exp - n_got)
    pw = summ.get("per_world") or {}
    if pw:
        ratios = np.asarray(list(pw.values()), dtype=np.float64)
        geom = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-9)))))
        reg_pen = reg_weight * float(np.mean(np.maximum(0.0, ratios - 1.00)))
    else:
        geom = float(summ.get("geom_mean", summ["mean"]))
        reg_pen = 0.0
    spw_pen = 0.50 * max(0.0, float(summ["spw_ratio"]) - 1.03)
    sw_rate = float(summ.get("sw_per_node_min", 0.0))
    sw_pen = (
        sw_rate_weight * max(0.0, sw_rate - sw_rate_cap)
        if (protocol == "fast" and np.isfinite(sw_rate))
        else 0.0
    )
    return geom + reg_pen + spw_pen + sw_pen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["fast", "native"], required=True)
    ap.add_argument("--version", choices=["v1", "v2", "v3"], default="v1")
    ap.add_argument("--val-split", choices=["cur6", "dev12", "fast_v3"], default="dev12")
    ap.add_argument("--objective", choices=["robust", "legacy"], default="robust")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.20)
    ap.add_argument("--sim-seconds", type=int, default=600)
    ap.add_argument("--val-seconds", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=4)
    ap.add_argument("--val-worlds", type=int, default=12)
    ap.add_argument("--init", default="", help="JSON with an initial param dict for this protocol")
    ap.add_argument("--out", default="")
    ap.add_argument("--scen-dir", default="experiments/scenarios/curriculum")
    ap.add_argument("--health", default="experiments/health/curriculum.jsonl")
    ap.add_argument(
        "--resume", action="store_true", help="restore ES state from es_state.json and continue"
    )
    ap.add_argument(
        "--sw-weight",
        type=float,
        default=0.0,
        help="legacy penalty weight on max(0, sw_ratio - 1.15)",
    )
    ap.add_argument("--sw-rate-cap", type=float, default=3.20)
    ap.add_argument("--sw-rate-weight", type=float, default=0.15)
    args = ap.parse_args()

    proto = args.protocol
    version = args.version
    out_dir = Path(args.out or f"experiments/runs/kin_cma_{version}_{proto}")
    out_dir.mkdir(parents=True, exist_ok=True)
    job_dir = out_dir / "jobs"
    scen_dir = Path(args.scen_dir)

    health = load_health(args.health)
    if args.val_split == "fast_v3":
        train_specs, val_specs = build_fast_v3_specs()
        if health:

            def _base_name(name: str) -> str:
                return name[:-3] if name.endswith("_p8") else name

            train_specs = [s for s in train_specs if health.get(_base_name(s.name), True)]
            val_specs = [s for s in val_specs if health.get(_base_name(s.name), True)]
    else:
        train_specs, cur_val_specs = build_curriculum_specs()
        if args.val_split == "dev12":
            val_specs, _ = build_extended_eval_specs()
        else:
            val_specs = cur_val_specs
        if health:
            train_specs = [s for s in train_specs if health.get(s.name, True)]
            val_specs = [s for s in val_specs if health.get(s.name, True)]
    val_specs = val_specs[: args.val_worlds]

    worlds: list[dict[str, Any]] = []
    for spec in train_specs:
        scen = ensure_scenario(spec, scen_dir)
        topo = scenario_topology(scen)
        worlds.append(
            {
                "name": spec.name,
                **scen,
                "ids": topo["ids"],
                "is_asym": spec.lanes_ew != spec.lanes_ns,
            }
        )
    val_worlds: list[dict[str, Any]] = []
    for spec in val_specs:
        scen = ensure_scenario(spec, scen_dir)
        topo = scenario_topology(scen)
        val_worlds.append(
            {
                "name": spec.name,
                **scen,
                "ids": topo["ids"],
                "is_asym": spec.lanes_ew != spec.lanes_ns,
            }
        )

    def base_jobs(wlist: list[dict[str, Any]], tag: str, seconds: int) -> list[dict[str, Any]]:
        jobs = []
        for w in wlist:
            jobs.append(
                {
                    "job_id": f"{tag}__{w['name']}",
                    "scenario_dir": w["scenario_dir"],
                    "roadnet": w["roadnet"],
                    "flow": w["flow"],
                    "protocol": proto,
                    "rl_ids": [],
                    "bg": "adv_mp",
                    "anchor_params": None,
                    "sim_seconds": seconds,
                    "collect": False,
                    "eval_p95": False,
                    "seed": 0,
                    "fixed_green_seconds": 30,
                    "budget_seconds": max(35.0, seconds * 0.06),
                }
            )
        return jobs

    base_path = out_dir / "base_train.json"
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        res = run_jobs_subprocess(
            base_jobs(worlds, "base", args.sim_seconds),
            job_dir=job_dir,
            workers=args.workers,
            budget_for=lambda j: float(j.get("budget_seconds", 120.0)),
            retries=2,
        )
        base = {r["job_id"].split("__", 1)[1]: r["metrics"] for r in res}
        missing_tr = [w["name"] for w in worlds if w["name"] not in base]
        if missing_tr:
            raise RuntimeError(f"Incomplete train baseline: missing {missing_tr}")
        base_path.write_text(json.dumps(base, indent=2), encoding="utf-8")

    val_base_path = out_dir / "base_val.json"
    if val_base_path.exists():
        val_base = json.loads(val_base_path.read_text(encoding="utf-8"))
    else:
        res = run_jobs_subprocess(
            base_jobs(val_worlds, "vb", args.val_seconds),
            job_dir=job_dir,
            workers=args.workers,
            budget_for=lambda j: float(j.get("budget_seconds", 120.0)),
            retries=2,
        )
        val_base = {r["job_id"].split("__", 1)[1]: r["metrics"] for r in res}
        missing_va = [w["name"] for w in val_worlds if w["name"] not in val_base]
        if missing_va:
            raise RuntimeError(f"Incomplete val baseline: missing {missing_va}")
        val_base_path.write_text(json.dumps(val_base, indent=2), encoding="utf-8")

    print(
        f"[worlds] train={len(worlds)} val={len(val_worlds)} (complete matched baseline)",
        flush=True,
    )

    def cand_jobs(
        thetas: list[np.ndarray], wlist: list[dict[str, Any]], tag: str, seconds: int
    ) -> list[dict[str, Any]]:
        jobs = []
        for ci, theta in enumerate(thetas):
            params = dict_from_theta(theta, proto, version)
            for w in wlist:
                jobs.append(
                    {
                        "job_id": f"{tag}_{ci}__{w['name']}",
                        "scenario_dir": w["scenario_dir"],
                        "roadnet": w["roadnet"],
                        "flow": w["flow"],
                        "protocol": proto,
                        "rl_ids": w["ids"],
                        "bg": "adv_mp",
                        "anchor_params": None,
                        "kinematic": params,
                        "sim_seconds": seconds,
                        "collect": False,
                        "eval_p95": False,
                        "seed": 0,
                        "fixed_green_seconds": 30,
                        "budget_seconds": max(35.0, seconds * 0.06),
                    }
                )
        return jobs

    def eval_thetas(
        thetas: list[np.ndarray],
        wlist: list[dict[str, Any]],
        base_map: dict[str, Any],
        tag: str,
        seconds: int,
    ) -> list[dict[str, Any]]:
        jobs = cand_jobs(thetas, wlist, tag, seconds)
        res = run_jobs_subprocess(
            jobs,
            job_dir=job_dir,
            workers=args.workers,
            budget_for=lambda j: float(j.get("budget_seconds", 60.0)),
            retries=2,
        )
        by_id = {r["job_id"]: r for r in res}
        out = []
        for ci in range(len(thetas)):
            sub = {k: v for k, v in by_id.items() if k.startswith(f"{tag}_{ci}__")}
            remapped = {k.split(f"{tag}_{ci}__", 1)[1]: v for k, v in sub.items()}
            summ = paired_summary(wlist, base_map, remapped, "")  # tag unused when remapped
            if args.objective == "legacy":
                summ["objective"] = objective_from_summary(summ, args.sw_weight)
            else:
                summ["objective"] = robust_objective_from_summary(
                    summ,
                    proto,
                    sw_rate_cap=args.sw_rate_cap,
                    sw_rate_weight=args.sw_rate_weight,
                )
            out.append(summ)
        return out

    lo, hi = bounds_for(proto, version)
    span = np.maximum(hi - lo, 1e-9)

    def to_unit(theta: np.ndarray) -> np.ndarray:
        return np.clip((theta - lo) / span, 0.0, 1.0)

    def from_unit(u: np.ndarray) -> np.ndarray:
        return lo + np.clip(u, 0.0, 1.0) * span

    if args.init and Path(args.init).exists():
        init = json.loads(Path(args.init).read_text(encoding="utf-8"))
        block = init.get(proto, init)
        mean_theta = clip_params(theta_from_dict(block, version), proto, version)
    else:
        defaults = KINEMATIC_ADVMP_V2 if version in ("v2", "v3") else KINEMATIC_ADVMP
        mean_theta = clip_params(theta_from_dict(defaults, version), proto, version)
    es = SepCMA(to_unit(mean_theta), args.sigma, pop=args.pop, seed=args.seed)

    best: dict[str, Any] | None = None
    log_path = out_dir / "cma_log.jsonl"
    state_path = out_dir / "es_state.json"
    start_gen = 1
    t0 = time.time()
    if args.resume and state_path.exists():
        es.load_state(json.loads(state_path.read_text(encoding="utf-8")))
        start_gen = es.gen + 1
    elif args.resume and log_path.exists():
        last = None
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("kind") == "gen":
                    last = rec
        if last is not None:
            es.mean = to_unit(np.asarray(last["theta"], dtype=np.float64))
            es.sigma = float(last["sigma"])
            es.gen = int(last["gen"])
            start_gen = es.gen + 1
    if args.resume and start_gen > 1:
        doc = json.loads((out_dir / f"best_{proto}.json").read_text(encoding="utf-8"))["best"]
        best = {
            "theta": np.asarray(doc["theta"], dtype=np.float64),
            "train": doc["train"],
            "val": doc["val"],
            "gen": doc["gen"],
        }
        print(
            f"[resume] gen={es.gen} sigma={es.sigma:.4f} best_gen={best['gen']} best_val={best['val']}",
            flush=True,
        )
    if start_gen == 1:
        init_theta = from_unit(es.mean)
        init_stats = eval_thetas([init_theta], worlds, base, "init", args.sim_seconds)[0]
        v_init = eval_thetas([init_theta], val_worlds, val_base, "vinit", args.val_seconds)[0]
        print(f"[init] train={init_stats} val={v_init} ({time.time() - t0:.0f}s)", flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "gen": 0,
                        "kind": "init",
                        "train": init_stats,
                        "val": v_init,
                        "theta": init_theta.tolist(),
                    }
                )
                + "\n"
            )
        best = {"theta": init_theta.copy(), "train": init_stats, "val": v_init, "gen": 0}

    for gen in range(start_gen, args.iters + 1):
        tg = time.time()
        us = es.ask()
        xs = np.stack([from_unit(u) for u in us])
        stats = eval_thetas(xs, worlds, base, f"g{gen}", args.sim_seconds)
        fs = np.array([s["objective"] if np.isfinite(s["objective"]) else 1e9 for s in stats])
        es.tell(us, fs)
        es.mean = np.clip(es.mean, 0.0, 1.0)
        mean_theta_now = from_unit(es.mean)
        order = np.argsort(fs)
        gen_best = stats[int(order[0])]
        gen_best_theta = xs[int(order[0])]
        msg = {
            "gen": gen,
            "kind": "gen",
            "gen_best": gen_best,
            "gen_best_objective": float(fs[int(order[0])]),
            "mean_objective": float(np.mean(fs)),
            "sigma": es.sigma,
            "theta": mean_theta_now.tolist(),
            "gen_best_theta": gen_best_theta.tolist(),
            "sw_weight": args.sw_weight,
            "version": version,
            "candidates": [
                {
                    "mean": s["mean"],
                    "geom_mean": s["geom_mean"],
                    "se": s["se"],
                    "spw_ratio": s["spw_ratio"],
                    "sw_ratio": s["sw_ratio"],
                    "sw_per_node_min": s["sw_per_node_min"],
                    "n": s["n"],
                    "n_expected": s["n_expected"],
                    "objective": s["objective"],
                }
                for s in stats
            ],
        }
        assert best is not None
        accepted = gen_best["objective"] < best["train"]["objective"]
        if accepted:
            msg["val"] = None
        if accepted or gen % args.val_every == 0:
            theta_check = mean_theta_now if gen % args.val_every == 0 else gen_best_theta
            v = eval_thetas(
                [clip_params(theta_check, proto, version)],
                val_worlds,
                val_base,
                f"v{gen}",
                args.val_seconds,
            )[0]
            msg["val"] = v
            msg["val_theta"] = theta_check.tolist()
            if accepted or v["objective"] < (
                best["val"]["objective"] if best.get("val") else float("inf")
            ):
                cand_best = {
                    "theta": theta_check.copy(),
                    "train": gen_best if accepted else best["train"],
                    "val": v,
                    "gen": gen,
                }
                if v["objective"] < (best["val"]["objective"] if best.get("val") else float("inf")):
                    best = cand_best
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(msg) + "\n")
        print(
            f"[gen {gen}] best_obj={fs[int(order[0])]:.4f} mean_obj={float(np.mean(fs)):.4f} "
            f"geom={gen_best['geom_mean']:.4f} ratio={gen_best['mean']:.4f}±{gen_best['se']:.4f} "
            f"spw={gen_best['spw_ratio']:.3f} sw/nm={gen_best['sw_per_node_min']:.2f} "
            f"n={int(gen_best['n'])}/{int(gen_best['n_expected'])} "
            f"sigma={es.sigma:.3f} ({time.time() - tg:.0f}s)",
            flush=True,
        )
        out_doc = {
            "protocol": proto,
            "version": version,
            "best": {
                "gen": best["gen"],
                "theta": best["theta"].tolist(),
                "params": dict_from_theta(best["theta"], proto, version),
                "train": best.get("train"),
                "val": best.get("val"),
            },
            "settings": {
                "iters": args.iters,
                "pop": args.pop,
                "sigma": args.sigma,
                "sim_seconds": args.sim_seconds,
                "val_seconds": args.val_seconds,
                "seed": args.seed,
                "version": version,
                "val_split": args.val_split,
                "objective": args.objective,
                "sw_rate_cap": args.sw_rate_cap,
                "sw_rate_weight": args.sw_rate_weight,
                "worlds": [w["name"] for w in worlds],
                "val_worlds": [w["name"] for w in val_worlds],
            },
        }
        (out_dir / f"best_{proto}.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
        state_path.write_text(json.dumps(es.state()), encoding="utf-8")

    print(
        "BEST "
        + json.dumps(
            json.loads((out_dir / f"best_{proto}.json").read_text(encoding="utf-8"))["best"]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
