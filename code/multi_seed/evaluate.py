"""Evaluate every completed multi-seed checkpoint under one protocol."""

from __future__ import annotations

import argparse
import csv
import gc
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("/root/autodl-tmp/visdrone")
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT), str(ROOT / "multi_seed")]

from common import (  # noqa: E402
    DATA,
    MAX_DET,
    RESULTS,
    RUN_SPECS,
    TEST_DATA,
    RunSpec,
    is_complete,
)


EVAL_CSV = RESULTS / "multi_seed_eval.csv"
SUMMARY_CSV = RESULTS / "multi_seed_eval_summary.csv"
VIEWS = (
    ("val", DATA, 640, False),
    ("val", DATA, 1280, False),
    ("val", DATA, 1280, True),
    ("testdev", TEST_DATA, 640, False),
    ("testdev", TEST_DATA, 1280, False),
    ("testdev", TEST_DATA, 1280, True),
)
FIELDS = [
    "model",
    "family",
    "seed",
    "run",
    "split",
    "imgsz",
    "tta",
    "mAP50",
    "mAP50_95",
    "precision",
    "recall",
    "best_epoch",
    "evaluated_at",
]


def key(row: dict) -> tuple[str, str, str, str]:
    return (
        row["family"],
        row["seed"],
        row["split"],
        f"{row['imgsz']}_{row['tta']}",
    )


def view_key(
    spec: RunSpec,
    split: str,
    imgsz: int,
    tta: bool,
) -> tuple[str, str, str, str]:
    return (
        spec.family,
        str(spec.seed),
        split,
        f"{imgsz}_{str(tta).lower()}",
    )


def existing_rows() -> dict[tuple[str, str, str, str], dict]:
    if not EVAL_CSV.is_file():
        return {}
    with EVAL_CSV.open(newline="", encoding="utf-8") as stream:
        return {key(row): row for row in csv.DictReader(stream)}


def append_row(row: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    exists = EVAL_CSV.is_file()
    with EVAL_CSV.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def evaluate(spec: RunSpec, split: str, data: Path, imgsz: int, tta: bool) -> dict:
    import torch
    from ultralytics import YOLO

    batches = (8, 4, 2, 1) if imgsz == 640 else (2, 1)
    for batch in batches:
        model = YOLO(str(spec.best))
        try:
            metrics = model.val(
                data=str(data),
                imgsz=imgsz,
                batch=batch,
                max_det=MAX_DET,
                augment=tta,
                device=0,
                workers=4,
                plots=False,
                save=False,
                verbose=False,
                rect=False,
            )
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
        else:
            print(f"{spec.name} {split} {imgsz} TTA={tta} evaluated at batch {batch}", flush=True)
            break
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{spec.name} {split} {imgsz} TTA={tta} ran out of memory at batch {batch}. Retrying.", flush=True)

    checkpoint_epoch = int(model.ckpt.get("epoch", -1))
    best_epoch = checkpoint_epoch + 1 if checkpoint_epoch >= 0 else ""
    return {
        "model": spec.label,
        "family": spec.family,
        "seed": spec.seed,
        "run": spec.name,
        "split": split,
        "imgsz": imgsz,
        "tta": str(tta).lower(),
        "mAP50": f"{metrics.box.map50:.6f}",
        "mAP50_95": f"{metrics.box.map:.6f}",
        "precision": f"{metrics.box.mp:.6f}",
        "recall": f"{metrics.box.mr:.6f}",
        "best_epoch": best_epoch,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_summary(rows: list[dict]) -> None:
    grouped: dict[tuple[str, str, int, str], list[dict]] = {}
    for row in rows:
        group = (
            row["model"],
            row["split"],
            int(row["imgsz"]),
            row["tta"],
        )
        grouped.setdefault(group, []).append(row)

    output = []
    for (model, split, imgsz, tta), group in sorted(grouped.items()):
        output.append(
            {
                "model": model,
                "split": split,
                "imgsz": imgsz,
                "tta": tta,
                "seeds": len(group),
                "mAP50_mean": f"{mean(float(r['mAP50']) for r in group):.6f}",
                "mAP50_std": f"{stdev(float(r['mAP50']) for r in group):.6f}" if len(group) > 1 else "",
                "mAP50_95_mean": f"{mean(float(r['mAP50_95']) for r in group):.6f}",
                "mAP50_95_std": f"{stdev(float(r['mAP50_95']) for r in group):.6f}" if len(group) > 1 else "",
            }
        )

    fieldnames = [
        "model",
        "split",
        "imgsz",
        "tta",
        "seeds",
        "mAP50_mean",
        "mAP50_std",
        "mAP50_95_mean",
        "mAP50_95_std",
    ]
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visdrone-only", action="store_true")
    args = parser.parse_args()
    rows = existing_rows()
    completed = [spec for spec in RUN_SPECS if is_complete(spec)]
    missing = [spec.name for spec in RUN_SPECS if not is_complete(spec)]
    if missing:
        print(f"Skipping incomplete runs: {missing}", flush=True)

    for spec in completed:
        for split, data, imgsz, tta in VIEWS:
            current_key = view_key(spec, split, imgsz, tta)
            if current_key in rows:
                print(
                    f"SKIP {spec.name} {split} {imgsz}{'+TTA' if tta else ''}",
                    flush=True,
                )
                continue
            row = evaluate(spec, split, data, imgsz, tta)
            rows[key(row)] = row
            append_row(row)
            print(
                f"{spec.name} {split} {imgsz}{'+TTA' if tta else ''}: "
                f"mAP50={row['mAP50']} mAP50-95={row['mAP50_95']}",
                flush=True,
            )

    write_summary(list(rows.values()))
    if missing:
        return 1
    if args.visdrone_only:
        return 0

    from uavdt_eval import main as uavdt_main

    return uavdt_main()


if __name__ == "__main__":
    raise SystemExit(main())
