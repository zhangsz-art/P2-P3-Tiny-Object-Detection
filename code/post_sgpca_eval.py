"""Evaluate saved models only after all three E4 training runs finish."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/autodl-tmp/visdrone")
RESULTS = ROOT / "results"
TRAIN_STATUS = RESULTS / "semantic_phase_context_queue_status.json"
EVAL_STATUS = RESULTS / "post_sgpca_eval_status.json"
PID_FILE = RESULTS / "post_sgpca_eval.pid"
STEPS = (
    ("efficiency", "strict_efficiency.py"),
    ("visdrone", "multi_seed/evaluate.py", "--visdrone-only"),
    ("uavdt", "multi_seed/uavdt_eval.py"),
    ("diagnostics", "strict_diagnostics.py"),
    ("checkpoint_audit", "checkpoint_audit.py"),
    ("operator_profile", "strict_operator_profile.py"),
)


def write_status(state: str, **details) -> None:
    payload = {
        "state": state,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **details,
    }
    temporary = EVAL_STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(EVAL_STATUS)


def training_state() -> str:
    try:
        return json.loads(TRAIN_STATUS.read_text(encoding="utf-8"))["state"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return "unknown"


def evaluate(only: list[str] | None) -> int:
    from common import RUN_SPECS, is_complete

    write_status("waiting_for_training")
    while training_state() != "done":
        if training_state() == "failed":
            write_status("blocked", reason="training queue failed")
            return 2
        time.sleep(60)
    missing = [spec.name for spec in RUN_SPECS if not is_complete(spec)]
    if missing:
        write_status("blocked", reason="incomplete training runs", runs=missing)
        return 2

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (ROOT / "runtime", ROOT, ROOT / "multi_seed")
    )
    environment["PYTHONIOENCODING"] = "utf-8"
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    status = {}
    for step, script, *arguments in STEPS:
        if only and step not in only:
            continue
        write_status("running", current=step, steps=status)
        print(f"starting {step}", flush=True)
        completed = subprocess.run(
            [sys.executable, "-u", str(ROOT / script), *arguments],
            cwd=ROOT, env=environment, check=False,
        )
        status[step] = completed.returncode
        print(f"{step} returncode={completed.returncode}", flush=True)
    failed = any(status.values())
    write_status("failed" if failed else "done", steps=status)
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=[step[0] for step in STEPS])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "multi_seed"))
    with (RESULTS / "post_sgpca_eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
        return evaluate(args.only)


if __name__ == "__main__":
    raise SystemExit(main())
