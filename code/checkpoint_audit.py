"""Record checkpoint identity and test function preservation at insertion."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import torch
import ultralytics
from common import E2_YAML, PRETRAINED, RESULTS, ROOT, RUN_SPECS, is_complete
from e7_body import install_body_candidate
from semantic_phase_context_model import install_semantic_phase_context
from ultralytics import YOLO


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_initialization() -> list[dict]:
    torch.manual_seed(0)
    model = YOLO(str(E2_YAML)).load(str(PRETRAINED)).model.eval()
    inputs = [torch.randn(1, 3, height, width) for height, width in ((96, 96), (96, 160))]
    output = []
    with torch.inference_mode():
        e2 = [model(image)[0] for image in inputs]
        install_body_candidate(model)
        model.eval()
        e3 = [model(image)[0] for image in inputs]
        install_semantic_phase_context(model)
        model.eval()
        e4 = [model(image)[0] for image in inputs]
        for image, base, phase, adapter in zip(inputs, e2, e3, e4):
            difference = {
                "shape": list(image.shape),
                "max_abs_e3_e2": (phase - base).abs().max().item(),
                "max_abs_e4_e3": (adapter - phase).abs().max().item(),
            }
            if not (torch.equal(phase, base) and torch.equal(adapter, phase)):
                raise ValueError(f"Initial output mismatch: {difference}")
            output.append(difference)
    return output


def checkpoint_record(spec) -> dict:
    checkpoint = torch.load(spec.best, map_location="cpu", weights_only=False)
    logged_fitness = checkpoint.get("train_metrics", {}).get("fitness")
    stored_epoch = int(checkpoint.get("epoch", -1))
    matching_epochs = []
    if stored_epoch < 0 and logged_fitness is not None:
        with (spec.directory / "results.csv").open(newline="") as stream:
            matching_epochs = [
                int(row["epoch"])
                for row in csv.DictReader(stream)
                if abs(float(row["metrics/mAP50-95(B)"]) - float(logged_fitness)) <= 0.0000051
            ]
    return {
        "model": spec.label,
        "seed": spec.seed,
        "run": spec.name,
        "checkpoint_sha256": digest(spec.best),
        "args_sha256": digest(spec.directory / "args.yaml"),
        "best_epoch": stored_epoch + 1 if stored_epoch >= 0 else (
            matching_epochs[0] if len(matching_epochs) == 1 else None
        ),
        "epoch_source": "checkpoint" if stored_epoch >= 0 else "matched stored fitness to rounded training log",
        "matching_epochs": matching_epochs,
        "selected_fitness": float(logged_fitness) if logged_fitness is not None else None,
    }


def main() -> None:
    torch.set_num_threads(2)
    if not all(is_complete(spec) for spec in RUN_SPECS):
        raise RuntimeError("Checkpoint audit requires completed training runs")
    payload = {
        "pretrained_sha256": digest(PRETRAINED),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip(),
        "model_sources": {
            name: digest(ROOT / name) for name in (
                "yolo11s-p2.yaml", "yolo11s-e2.yaml", "e7_body.py",
                "semantic_phase_context_model.py",
            )
        },
        "runs": [checkpoint_record(spec) for spec in RUN_SPECS],
        "initialization": verify_initialization(),
    }
    out = RESULTS / "sgpca_checkpoint_audit.json"
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(out)


if __name__ == "__main__":
    main()
