"""Isolated subprocess execution of TinyTSC rollout jobs.

Each job runs in its own OS process (``python -m tinytsc.job_worker``) started in
a new session, so a CityFlow engine can never leak across jobs and every child
can be reaped as a process group. A watchdog retires any job that exceeds its
budget instead of stalling the caller.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import pickle
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ACTIVE_PGIDS: set[int] = set()


def _kill_group(pid: int, proc: subprocess.Popen[bytes] | None = None) -> None:
    # Each child starts with start_new_session=True, so its PGID equals its PID.
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)
    if proc is not None:
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=2.0)
    _ACTIVE_PGIDS.discard(pid)


def _kill_all() -> None:
    for pid in list(_ACTIVE_PGIDS):
        _kill_group(pid)


atexit.register(_kill_all)


def _handle_signal(signum: int, _frame: Any) -> None:
    _kill_all()
    raise SystemExit(128 + signum)


def install_signal_handlers() -> None:
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, _handle_signal)


def run_jobs_subprocess(
    jobs: list[dict[str, Any]],
    *,
    job_dir: Path,
    workers: int,
    budget_for: Callable[[dict[str, Any]], float],
    in_process: bool = False,
    retries: int = 1,
) -> list[dict[str, Any]]:
    """Run jobs; retries failed/timed-out jobs up to ``retries`` times."""
    if not jobs:
        return []
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    by_id: dict[str, dict[str, Any]] = {}
    for j in jobs:
        jid = str(j["job_id"])
        if jid in by_id:
            raise ValueError(f"Duplicate job_id in batch: {jid!r}")
        by_id[jid] = j

    if in_process:
        from tinytsc.job_runner import run_job

        return [run_job(j) for j in jobs]

    job_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    attempts: dict[str, int] = {jid: 0 for jid in by_id}
    queue = list(jobs)
    running: dict[str, tuple[subprocess.Popen[bytes], str, str, float, float]] = {}

    try:
        while queue or running:
            while queue and len(running) < workers:
                job = queue.pop(0)
                jid = str(job["job_id"])
                attempts[jid] = attempts.get(jid, 0) + 1
                in_path = str(job_dir / f"{jid}.job.pkl")
                out_path = str(job_dir / f"{jid}.res.pkl")
                if os.path.exists(out_path):
                    os.remove(out_path)
                with open(in_path, "wb") as f:
                    pickle.dump(job, f)
                with open(str(job_dir / f"{jid}.log"), "wb") as log_f:
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "tinytsc.job_worker", in_path, out_path],
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                _ACTIVE_PGIDS.add(proc.pid)
                running[jid] = (proc, in_path, out_path, time.monotonic(), float(budget_for(job)))
            for jid, (proc, in_path, out_path, t0, budget) in list(running.items()):
                rc = proc.poll()
                if rc is not None:
                    if os.path.exists(out_path):
                        with open(out_path, "rb") as f:
                            done[jid] = pickle.load(f)
                        os.remove(out_path)
                    else:
                        print(
                            f"[warn] job {jid} exited rc={rc} without a result "
                            f"(attempt {attempts[jid]}/{retries + 1})",
                            flush=True,
                        )
                        if attempts[jid] <= retries:
                            queue.append(by_id[jid])
                    if os.path.exists(in_path):
                        os.remove(in_path)
                    _kill_group(proc.pid, proc)
                    del running[jid]
                elif time.monotonic() - t0 > budget:
                    print(
                        f"[warn] job {jid} exceeded {budget:.0f}s, killing "
                        f"(attempt {attempts[jid]}/{retries + 1})",
                        flush=True,
                    )
                    _kill_group(proc.pid, proc)
                    if os.path.exists(in_path):
                        os.remove(in_path)
                    del running[jid]
                    if attempts[jid] <= retries:
                        queue.append(by_id[jid])
            time.sleep(0.2)
    finally:
        for proc, _, _, _, _ in list(running.values()):
            _kill_group(proc.pid, proc)
        _kill_all()

    missing = [j["job_id"] for j in jobs if j["job_id"] not in done]
    if missing:
        print(f"[warn] permanently failed {len(missing)} jobs: {missing[:4]}", flush=True)
    return [done[j["job_id"]] for j in jobs if j["job_id"] in done]
