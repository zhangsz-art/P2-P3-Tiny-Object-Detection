"""Zero-shot UAVDT vehicle-only evaluation for the current run set."""

from __future__ import annotations

import csv
import gc
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path("/root/autodl-tmp/visdrone")
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT), str(ROOT / "multi_seed")]

from common import RESULTS, RUN_SPECS, RunSpec, is_complete  # noqa: E402


UAVDT = ROOT / "datasets" / "UAVDT" / "uavdt" / "UAVDT_rz"
EVAL_CSV = RESULTS / "multi_seed_uavdt_vehicle_only.csv"
SUMMARY_CSV = RESULTS / "multi_seed_uavdt_vehicle_only_summary.csv"
SPLITS = ("val", "test")
VIEWS = (640, 1280)
# Identical batching and letterboxing for all detectors within each view.
BATCH = {640: 1, 1280: 1}
VISDRONE_VEHICLE_CLASSES = (3, 4, 5, 8)
UAVDT_VEHICLE_CLASSES = (0, 1, 2)
FIELDS = [
    "model",
    "family",
    "seed",
    "run",
    "split",
    "imgsz",
    "mAP50",
    "mAP50_95",
    "n_gt",
    "n_det",
    "seconds",
    "evaluated_at",
]


def image_paths(split: str) -> list[str]:
    directory = UAVDT / split / "images"
    return sorted(
        str(path)
        for extension in ("*.jpg", "*.png")
        for path in directory.glob(extension)
    )


def load_ground_truth(label_path: Path, width: int, height: int) -> np.ndarray:
    if not label_path.is_file():
        return np.zeros((0, 4), dtype=np.float32)
    boxes = []
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        values = line.split()
        if len(values) != 5 or int(float(values[0])) not in UAVDT_VEHICLE_CLASSES:
            continue
        center_x, center_y, box_w, box_h = (float(v) for v in values[1:5])
        boxes.append(
            [
                (center_x - box_w / 2) * width,
                (center_y - box_h / 2) * height,
                (center_x + box_w / 2) * width,
                (center_y + box_h / 2) * height,
            ]
        )
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def iou_matrix(ground_truth: np.ndarray, detections: np.ndarray) -> np.ndarray:
    if len(ground_truth) == 0 or len(detections) == 0:
        return np.zeros((len(ground_truth), len(detections)), dtype=np.float32)
    left_top = np.maximum(
        ground_truth[:, None, :2],
        detections[None, :, :2],
    )
    right_bottom = np.minimum(
        ground_truth[:, None, 2:],
        detections[None, :, 2:],
    )
    intersection = np.clip(right_bottom - left_top, 0, None).prod(axis=2)
    ground_area = np.prod(ground_truth[:, 2:] - ground_truth[:, :2], axis=1)
    detection_area = np.prod(detections[:, 2:] - detections[:, :2], axis=1)
    union = ground_area[:, None] + detection_area[None, :] - intersection
    return intersection / np.clip(union, 1e-9, None)


def match_image(ground_truth: np.ndarray, detections: np.ndarray) -> np.ndarray:
    true_positives = np.zeros((len(detections), 10), dtype=bool)
    if len(ground_truth) == 0 or len(detections) == 0:
        return true_positives

    overlaps = iou_matrix(ground_truth, detections)
    for index, threshold in enumerate(np.arange(0.5, 1.0, 0.05)):
        pairs = np.argwhere(overlaps >= threshold)
        if len(pairs) == 0:
            continue
        order = np.argsort(-overlaps[pairs[:, 0], pairs[:, 1]])
        used_ground_truth: set[int] = set()
        used_detection: set[int] = set()
        for gt_index, detection_index in pairs[order]:
            if gt_index in used_ground_truth or detection_index in used_detection:
                continue
            used_ground_truth.add(int(gt_index))
            used_detection.add(int(detection_index))
            true_positives[detection_index, index] = True
    return true_positives


def average_precision(
    true_positives: np.ndarray,
    confidence: np.ndarray,
    ground_truth_count: int,
) -> np.ndarray:
    from ultralytics.utils.metrics import compute_ap

    if ground_truth_count == 0 or len(true_positives) == 0:
        return np.zeros(10, dtype=np.float64)

    order = np.argsort(-confidence)
    true_positives = true_positives[order]
    cumulative_tp = true_positives.cumsum(axis=0).astype(np.float64)
    cumulative_fp = (~true_positives).cumsum(axis=0).astype(np.float64)
    recall = cumulative_tp / (ground_truth_count + 1e-16)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
    return np.asarray(
        [float(compute_ap(recall[:, i], precision[:, i])[0]) for i in range(10)]
    )


def result_key(row: dict) -> tuple[str, str, str, str]:
    return (
        row["family"],
        str(row["seed"]),
        row["split"],
        str(row["imgsz"]),
    )


def load_rows() -> dict[tuple[str, str, str, str], dict]:
    if not EVAL_CSV.is_file():
        return {}
    with EVAL_CSV.open(newline="", encoding="utf-8") as stream:
        return {result_key(row): row for row in csv.DictReader(stream)}


def append_row(row: dict) -> None:
    exists = EVAL_CSV.is_file()
    with EVAL_CSV.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def evaluate_model(
    model,
    spec: RunSpec,
    split: str,
    images: list[str],
    imgsz: int,
) -> dict:
    import torch

    started = time.time()
    batch = BATCH[imgsz]
    ground_truth_count = 0
    detection_count = 0
    all_tp: list[np.ndarray] = []
    all_confidence: list[np.ndarray] = []

    with TemporaryDirectory(prefix="uavdt-images-") as directory:
        # A file source streams according to batch; a Python list is loaded as one batch.
        manifest = Path(directory) / "images.txt"
        manifest.write_text("\n".join(images) + "\n", encoding="utf-8")
        for result in model.predict(
            str(manifest),
            imgsz=imgsz,
            conf=0.001,
            iou=0.7,
            classes=list(VISDRONE_VEHICLE_CLASSES),
            agnostic_nms=True,
            max_det=300,
            rect=True,
            batch=batch,
            stream=True,
            verbose=False,
            device=0,
        ):
            image_path = Path(str(result.path))
            label_path = Path(
                str(image_path).replace("/images/", "/labels/")
            ).with_suffix(".txt")
            height, width = result.orig_shape
            ground_truth = load_ground_truth(label_path, width, height)

            boxes = result.boxes
            coordinates = boxes.xyxy.cpu().numpy()
            confidence = boxes.conf.cpu().numpy()

            ground_truth_count += len(ground_truth)
            detection_count += len(confidence)
            all_tp.append(match_image(ground_truth, coordinates))
            all_confidence.append(confidence)

    true_positives = (
        np.vstack(all_tp) if all_tp else np.zeros((0, 10), dtype=bool)
    )
    confidence = (
        np.concatenate(all_confidence)
        if all_confidence
        else np.zeros(0, dtype=np.float32)
    )
    ap = average_precision(true_positives, confidence, ground_truth_count)
    torch.cuda.empty_cache()

    return {
        "model": spec.label,
        "family": spec.family,
        "seed": spec.seed,
        "run": spec.name,
        "split": split,
        "imgsz": imgsz,
        "mAP50": f"{ap[0]:.6f}",
        "mAP50_95": f"{ap.mean():.6f}",
        "n_gt": ground_truth_count,
        "n_det": detection_count,
        "seconds": f"{time.time() - started:.1f}",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }


def write_summary(rows: list[dict]) -> None:
    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault(
            (row["model"], row["split"], int(row["imgsz"])),
            [],
        ).append(row)

    output = []
    for (model, split, imgsz), group in sorted(grouped.items()):
        output.append(
            {
                "model": model,
                "split": split,
                "imgsz": imgsz,
                "seeds": len(group),
                "mAP50_mean": f"{mean(float(r['mAP50']) for r in group):.6f}",
                "mAP50_std": f"{stdev(float(r['mAP50']) for r in group):.6f}" if len(group) > 1 else "",
                "mAP50_95_mean": f"{mean(float(r['mAP50_95']) for r in group):.6f}",
                "mAP50_95_std": f"{stdev(float(r['mAP50_95']) for r in group):.6f}" if len(group) > 1 else "",
            }
        )

    fields = [
        "model",
        "split",
        "imgsz",
        "seeds",
        "mAP50_mean",
        "mAP50_std",
        "mAP50_95_mean",
        "mAP50_95_std",
    ]
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


def main() -> int:
    from ultralytics import YOLO

    completed = [spec for spec in RUN_SPECS if is_complete(spec)]
    if len(completed) != len(RUN_SPECS):
        raise RuntimeError("UAVDT requires every scheduled checkpoint to finish")
    images = {split: image_paths(split) for split in SPLITS}
    for split, paths in images.items():
        if not paths:
            raise FileNotFoundError(f"No UAVDT {split} images under {UAVDT}")
        print(f"UAVDT {split}: {len(paths)} images", flush=True)

    rows = load_rows()
    for spec in completed:
        pending = [
            (split, imgsz)
            for split in SPLITS
            for imgsz in VIEWS
            if (
                spec.family,
                str(spec.seed),
                split,
                str(imgsz),
            )
            not in rows
        ]
        if not pending:
            continue

        model = YOLO(str(spec.best))
        for split, imgsz in pending:
            row = evaluate_model(model, spec, split, images[split], imgsz)
            rows[result_key(row)] = row
            append_row(row)
            print(
                f"UAVDT {spec.name} {split} {imgsz}: "
                f"mAP50={row['mAP50']} mAP50-95={row['mAP50_95']}",
                flush=True,
            )
        del model
        gc.collect()

        import torch

        torch.cuda.empty_cache()

    write_summary(list(rows.values()))
    return 0 if len(completed) == len(RUN_SPECS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
