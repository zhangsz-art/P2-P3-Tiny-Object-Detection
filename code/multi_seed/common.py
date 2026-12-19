"""Shared definitions for the clean VisDrone multi-seed reproduction."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


ROOT = Path("/root/autodl-tmp/visdrone")
RUNTIME = ROOT / "runtime"
RUNS = ROOT / "runs" / "visdrone"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"

DATA = ROOT / "VisDrone.yaml"
TEST_DATA = ROOT / "VisDrone-testdev.yaml"
PRETRAINED = ROOT / "yolo11s.pt"
E1_YAML = ROOT / "yolo11s-p2.yaml"
E2_YAML = ROOT / "yolo11s-e2.yaml"

EPOCHS = 100
BATCH = 20
IMGSZ = 640
# Leave this at the Ultralytics default in the entry point. Its validator
# raises it to the maximum label count on each evaluated split.
MAX_DET = 300
WORKERS = 12


@dataclass(frozen=True)
class RunSpec:
    label: str
    family: str
    seed: int

    @property
    def name(self) -> str:
        if self.family in {"v8s", "v10s"}:
            return f"vd_ms_cmp_{self.family}_s{self.seed}"
        return f"vd_ms_{self.family}_s{self.seed}"

    @property
    def directory(self) -> Path:
        return RUNS / self.name

    @property
    def best(self) -> Path:
        return self.directory / "weights" / "best.pt"

    @property
    def last(self) -> Path:
        return self.directory / "weights" / "last.pt"


RUN_SPECS = [
    *[
        RunSpec(label=label, family=family, seed=seed)
        for family, label in (
            ("e0", "E0"),
            ("e1", "E1"),
            ("e2", "E2"),
            ("e3", "E3"),
            ("sgpca", "E4"),
        )
        for seed in (0, 1, 2)
    ],
    RunSpec(label="YOLOv10s", family="v10s", seed=0),
    RunSpec(label="YOLOv8s", family="v8s", seed=0),
]


def recorded_epochs(run_dir: Path) -> set[int]:
    results = run_dir / "results.csv"
    if not results.is_file():
        return set()
    epochs: set[int] = set()
    with results.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                epochs.add(int(float(row["epoch"])))
            except (KeyError, TypeError, ValueError):
                continue
    return epochs


def is_complete(spec: RunSpec) -> bool:
    epochs = recorded_epochs(spec.directory)
    return (
        len(epochs) == EPOCHS
        and min(epochs) == 1
        and max(epochs) == EPOCHS
        and spec.best.is_file()
        and spec.last.is_file()
    )


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

