"""Keep (re)starting a generation until the dataset is complete.

Safe after crashes, reboots and container restarts because ``--resume`` skips episodes already on disk. Each attempt is a fresh
process (Isaac's ``SimulationApp.close()`` kills the interpreter). Run INSIDE the container, ideally in tmux or ``docker exec -d``:

    python -m physiworld_uav.experiments.until_complete experiment=pilot

Stops when index.json says complete, after MAX_ATTEMPTS (env, default 5), or when an attempt writes nothing new.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from physiworld_uav.config.compose import compose, to_plain
from physiworld_uav.experiments.generate import dataset_dir


def index_status(overrides: list[str]) -> tuple[str, int, int | None]:
    """('complete'|'incomplete'|'noindex', n_written, n_planned) from the dataset's index.json."""
    idx = dataset_dir(to_plain(compose(overrides))) / "index.json"
    try:
        d = json.loads(idx.read_text())
        return ("complete" if d["complete"] else "incomplete"), int(d["n_written"]), d.get("n_planned")
    except Exception:  # noqa: BLE001
        return "noindex", 0, 0


def main(argv: list[str] | None = None) -> int:
    overrides = list(sys.argv[1:] if argv is None else argv)
    max_attempts = int(os.environ.get("MAX_ATTEMPTS", "5"))
    last_written = None
    for attempt in range(1, max_attempts + 1):
        subprocess.run([sys.executable, "-m", "physiworld_uav.experiments.generate", "run", *overrides, "--resume"])
        state, written, planned = index_status(overrides)
        print(f"attempt {attempt}: {state} {written} {planned}", flush=True)
        if state == "complete":
            return 0
        if last_written == written:
            print("no progress since the previous attempt; stopping", flush=True)
            return 1
        last_written = written
        time.sleep(30)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
