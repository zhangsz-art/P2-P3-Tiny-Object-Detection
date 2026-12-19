"""Sequential, resumable E0-E3 and external-baseline training queue."""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


ROOT = Path("/root/autodl-tmp/visdrone")
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT), str(ROOT / "multi_seed")]

from common import (  # noqa: E402
    BATCH,
    DATA,
    E1_YAML,
    E2_YAML,
    EPOCHS,
    IMGSZ,
    LOGS,
    MAX_DET,
    PRETRAINED,
    RESULTS,
    RUNS,
    RUN_SPECS,
    WORKERS,
    RunSpec,
    is_complete,
    seed_everything,
)


STATUS_PATH = RESULTS / "multi_seed_status.json"
LOCK_PATH = LOGS / "multi_seed_queue.lock"


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def write_status(payload: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    temporary = STATUS_PATH.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(STATUS_PATH)


def model_source(spec: RunSpec, yolo):
    if spec.family == "e1":
        return yolo(str(E1_YAML)).load(str(PRETRAINED))
    if spec.family in {"e2", "e3"}:
        return yolo(str(E2_YAML)).load(str(PRETRAINED))

    weights = {
        "e0": PRETRAINED,
        "v8s": ROOT / "yolov8s.pt",
        "v10s": ROOT / "yolov10s.pt",
    }
    path = weights[spec.family]
    if not path.is_file():
        raise FileNotFoundError(f"Missing pretrained weights: {path}")
    return yolo(str(path))


def train_spec(spec: RunSpec) -> None:
    import torch
    from ultralytics import YOLO

    from e7_body import E7Trainer

    if is_complete(spec):
        log(f"SKIP {spec.name}: 100 epochs and both checkpoints exist")
        return

    if spec.directory.exists() and not spec.last.is_file():
        raise RuntimeError(
            f"{spec.name} is incomplete but has no resumable last.pt"
        )

    seed_everything(spec.seed)
    trainer = E7Trainer if spec.family == "e3" else None

    if spec.last.is_file():
        checkpoint = str(spec.last)
        log(f"RESUME {spec.name} from {checkpoint}")
        model = YOLO(checkpoint)
        arguments = {
            "resume": checkpoint,
            "device": 0,
        }
        if trainer is not None:
            arguments["trainer"] = trainer
        model.train(**arguments)
    else:
        log(f"START {spec.name}: {spec.label}, seed={spec.seed}")
        model = model_source(spec, YOLO)
        arguments = {
            "data": str(DATA),
            "epochs": EPOCHS,
            "batch": BATCH,
            "imgsz": IMGSZ,
            "fraction": 1.0,
            "device": 0,
            "workers": WORKERS,
            "seed": spec.seed,
            "deterministic": True,
            "patience": EPOCHS,
            "project": str(RUNS),
            "name": spec.name,
            "exist_ok": False,
            "plots": True,
            "save": True,
            "save_period": -1,
            "val": True,
            "max_det": MAX_DET,
            "cache": False,
            "amp": True,
        }
        if trainer is not None:
            arguments["trainer"] = trainer
        model.train(**arguments)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not is_complete(spec):
        raise RuntimeError(f"{spec.name} did not produce a complete 100-epoch run")
    log(f"DONE {spec.name}: best={spec.best}")


def run_attempts(spec: RunSpec, attempts: int = 3) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            train_spec(spec)
            return True
        except Exception:
            log(f"ERROR {spec.name}, attempt {attempt}/{attempts}")
            traceback.print_exc()
            if is_complete(spec):
                return True
            if attempt < attempts:
                time.sleep(30)
    return False


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock_stream = LOCK_PATH.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"Another queue owns {LOCK_PATH}; exiting")
        return 2

    lock_stream.write(str(os.getpid()))
    lock_stream.flush()

    failures: list[str] = []
    started = timestamp()
    log(f"QUEUE START pid={os.getpid()} jobs={len(RUN_SPECS)}")
    for index, spec in enumerate(RUN_SPECS, start=1):
        log(f"JOB {index}/{len(RUN_SPECS)} {spec.name}")
        write_status(
            {
                "state": "running",
                "pid": os.getpid(),
                "started": started,
                "current": spec.name,
                "completed": [
                    item.name for item in RUN_SPECS if is_complete(item)
                ],
                "failures": failures,
            }
        )
        if not run_attempts(spec):
            failures.append(spec.name)

    train_complete = all(is_complete(spec) for spec in RUN_SPECS)
    eval_returncode = None
    if train_complete:
        log("All training jobs completed; starting evaluation")
        import subprocess

        eval_returncode = subprocess.run(
            [sys.executable, "-u", str(ROOT / "multi_seed" / "evaluate.py")],
            cwd=ROOT,
            check=False,
        ).returncode
        if eval_returncode != 0:
            failures.append(f"evaluation:{eval_returncode}")
    else:
        log("Evaluation skipped because one or more training jobs are incomplete")

    write_status(
        {
            "state": "done" if not failures else "failed",
            "pid": os.getpid(),
            "started": started,
            "finished": timestamp(),
            "completed": [
                item.name for item in RUN_SPECS if is_complete(item)
            ],
            "failures": failures,
            "evaluation_returncode": eval_returncode,
        }
    )
    log(f"QUEUE END failures={failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

