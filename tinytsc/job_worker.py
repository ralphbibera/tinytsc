"""Run one TinyTSC rollout job in its own OS process.

The parent writes the job to a pickle file, starts this module as a subprocess,
and reads the result pickle. This keeps every CityFlow engine isolated in its
own process and avoids long-lived pools sharing an IPC channel.
"""

from __future__ import annotations

import os
import pickle
import sys


def main() -> None:
    job_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(job_path, "rb") as f:
        job = pickle.load(f)

    from tinytsc.job_runner import run_job

    result = run_job(job)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(result, f)
    os.replace(tmp_path, out_path)


if __name__ == "__main__":
    main()
