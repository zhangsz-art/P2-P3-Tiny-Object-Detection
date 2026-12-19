"""Train the semantic phase context candidate with the E3 seed protocol."""

from __future__ import annotations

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


SEED = 0
NAME = "vd_ms_sgpca_s0"
RUN_DIR = RUNS / NAME
LAST = RUN_DIR / "weights" / "last.pt"
BEST = RUN_DIR / "weights" / "best.pt"
STATUS = ROOT / "results" / "semantic_phase_context_status.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_status(payload: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(STATUS)


def completed_epochs() -> int:
    results = RUN_DIR / "results.csv"
    if not results.is_file():
        return 0
    with results.open(encoding="utf-8") as stream:
        return max(0, sum(1 for _ in stream) - 1)


def training_arguments() -> dict:
    return {
        "data": str(DATA),
        "epochs": EPOCHS,
        "batch": BATCH,
        "imgsz": IMGSZ,
        "fraction": 1.0,
        "device": 0,
        "workers": WORKERS,
        "seed": SEED,
        "deterministic": True,
        "patience": EPOCHS,
        "project": str(RUNS),
        "name": NAME,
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
    from ultralytics import YOLO

    from semantic_phase_context_model import (
        ADAPTER_CLIP_NORM,
        ADAPTER_LR,
        ADAPTER_WEIGHT_DECAY,
        SemanticPhaseContextTrainer,
    )

    seed_everything(SEED)
    arguments = training_arguments()
    previous = (
        json.loads(STATUS.read_text(encoding="utf-8"))
        if STATUS.is_file()
        else {}
    )
    if LAST.is_file():
        write_status(
            {
                **previous,
                "state": "running",
                "resumed_from": str(LAST),
                "completed_epochs": completed_epochs(),
                "seed": SEED,
            }
        )
        YOLO(str(LAST)).train(
            trainer=SemanticPhaseContextTrainer,
            resume=str(LAST),
            device=0,
        )
    else:
        if RUN_DIR.exists():
            raise FileExistsError(
                f"{RUN_DIR} exists without a resumable last.pt"
            )
        write_status(
            {
                **previous,
                "state": "running",
                "seed": SEED,
                "name": NAME,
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
            }
        )
        YOLO(str(E2_YAML)).load(str(PRETRAINED)).train(
            trainer=SemanticPhaseContextTrainer,
            **arguments,
        )
    epochs = completed_epochs()
    if epochs != EPOCHS or not LAST.is_file():
        raise RuntimeError(
            f"Training stopped after {epochs}/{EPOCHS} epochs"
        )
    write_status(
        {
            **previous,
            "state": "done",
            "seed": SEED,
            "name": NAME,
            "completed_epochs": epochs,
            "best": str(BEST),
            "last": str(LAST),
        }
    )


if __name__ == "__main__":
    main()
