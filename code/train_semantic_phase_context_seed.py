"""Train one SG-PCA seed with the same recipe as the seed-0 run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path("/root/autodl-tmp/visdrone")
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT), str(ROOT / "multi_seed")]

from common import (  # noqa: E402
    BATCH,
    DATA,
    E2_YAML,
    EPOCHS,
    IMGSZ,
    MAX_DET,
    PRETRAINED,
    RUNS,
    WORKERS,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=(1, 2))
    return parser.parse_args()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def recorded_epochs(results: Path) -> set[int]:
    if not results.is_file():
        return set()
    import csv

    epochs = set()
    with results.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                epochs.add(int(float(row["epoch"])))
            except (KeyError, TypeError, ValueError):
                continue
    return epochs


def training_arguments(seed: int, name: str) -> dict:
    return {
        "data": str(DATA),
        "epochs": EPOCHS,
        "batch": BATCH,
        "imgsz": IMGSZ,
        "fraction": 1.0,
        "device": 0,
        "workers": WORKERS,
        "seed": seed,
        "deterministic": True,
        "patience": EPOCHS,
        "project": str(RUNS),
        "name": name,
        "exist_ok": False,
        "plots": True,
        "save": True,
        "save_period": -1,
        "val": True,
        "max_det": MAX_DET,
        "cache": False,
        "amp": True,
    }


def main() -> None:
    args = parse_args()
    seed = args.seed
    name = f"vd_ms_sgpca_s{seed}"
    run_dir = RUNS / name
    last = run_dir / "weights" / "last.pt"
    best = run_dir / "weights" / "best.pt"
    results = run_dir / "results.csv"
    status_path = (
        ROOT / "results" / f"semantic_phase_context_s{seed}_status.json"
    )

    from ultralytics import YOLO

    from semantic_phase_context_model import (
        ADAPTER_CLIP_NORM,
        ADAPTER_LR,
        ADAPTER_WEIGHT_DECAY,
        SemanticPhaseContextTrainer,
    )

    seed_everything(seed)
    previous = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.is_file()
        else {}
    )
    write_json_atomic(
        status_path,
        {
            **previous,
            "state": "running",
            "seed": seed,
            "name": name,
            "completed_epochs": len(recorded_epochs(results)),
        },
    )

    if last.is_file():
        YOLO(str(last)).train(
            trainer=SemanticPhaseContextTrainer,
            resume=str(last),
            device=0,
        )
    else:
        if run_dir.exists():
            raise FileExistsError(
                f"{run_dir} exists without a resumable last.pt"
            )
        arguments = training_arguments(seed, name)
        write_json_atomic(
            status_path,
            {
                **previous,
                "state": "running",
                "seed": seed,
                "name": name,
                "model_source": str(E2_YAML),
                "pretrained": str(PRETRAINED),
                "pretrained_sha256": digest(PRETRAINED),
                "arguments": arguments,
                "adapter_optimizer": {
                    "name": "AdamW",
                    "learning_rate": ADAPTER_LR,
                    "weight_decay": ADAPTER_WEIGHT_DECAY,
                    "gradient_clip_norm": ADAPTER_CLIP_NORM,
                    "learning_rate_schedule": "constant",
                    "scope": "context_adapter only",
                },
                "base_optimizer": "E3 auto MuSGD schedule",
                "initialization": "E3 zero-initialized residual adapter",
                "structural_change": (
                    "E3 plus SemanticPhaseContext global P3/P4/P5 "
                    "and semantic-gated final P2 residual"
                ),
            },
        )
        YOLO(str(E2_YAML)).load(str(PRETRAINED)).train(
            trainer=SemanticPhaseContextTrainer,
            **arguments,
        )

    epochs = recorded_epochs(results)
    expected = set(range(1, EPOCHS + 1))
    if epochs != expected or not last.is_file():
        missing = sorted(expected - epochs)
        raise RuntimeError(
            f"{name} stopped after {len(epochs)}/{EPOCHS} epochs; "
            f"first missing epoch: {missing[0] if missing else 'unknown'}"
        )
    write_json_atomic(
        status_path,
        {
            **previous,
            "state": "done",
            "seed": seed,
            "name": name,
            "completed_epochs": EPOCHS,
            "best": str(best),
            "last": str(last),
        },
    )


if __name__ == "__main__":
    main()
