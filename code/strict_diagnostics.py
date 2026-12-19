"""Strict size-stratified recall and detection-error diagnostics.

The script evaluates every prediction once and derives both analyses from the
same class-aware greedy matching pass. It is intentionally resumable so that a
long GPU job can be restarted without re-running completed model/seed/view
combinations.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


ROOT = Path("/root/autodl-tmp/visdrone")
RUNS = ROOT / "runs" / "visdrone"
DATA = ROOT / "datasets" / "VisDrone" / "VisDrone2019-DET-val"
RESULTS = ROOT / "results"

RUN_NAMES = {
    "E0": "vd_ms_e0",
    "E1": "vd_ms_e1",
    "E2": "vd_ms_e2",
    "E3": "vd_ms_e3",
    "E4": "vd_ms_sgpca",
}
BUCKETS = (
    ("0-8", 0.0, 8.0),
    ("8-16", 8.0, 16.0),
    ("16-32", 16.0, 32.0),
    ("32-64", 32.0, 64.0),
    ("64-128", 64.0, 128.0),
    ("128+", 128.0, float("inf")),
)
CONF = 0.25
NMS_IOU = 0.7
MATCH_IOU = 0.5
LOCALIZATION_IOU = 0.1
MAX_DET = 902
TEXTURE_STRATA = ("low", "middle", "high")
MIN_BACKGROUND_PAIRS = 64

SIZE_FIELDS = [
    "model",
    "seed",
    "imgsz",
    "bucket",
    "ground_truth",
    "matched",
    "recall",
]
ERROR_FIELDS = [
    "model",
    "seed",
    "imgsz",
    "images",
    "ground_truth",
    "tp",
    "localization",
    "duplicate",
    "background",
    "fn",
    "precision",
    "recall",
    *[f"gt_{bucket}" for bucket, _, _ in BUCKETS],
    *[f"tp_{bucket}" for bucket, _, _ in BUCKETS],
    *[f"fn_{bucket}" for bucket, _, _ in BUCKETS],
]
TEXTURE_FIELDS = ["model", "seed", "imgsz", "stratum", "ground_truth", "matched", "recall"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(RUN_NAMES),
        choices=list(RUN_NAMES),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--views", nargs="+", type=int, default=[640, 1280])
    parser.add_argument(
        "--size-out",
        type=Path,
        default=RESULTS / "strict_size_recall.csv",
    )
    parser.add_argument(
        "--error-out",
        type=Path,
        default=RESULTS / "strict_error_decomposition.csv",
    )
    parser.add_argument("--texture-out", type=Path, default=RESULTS / "strict_medium_texture.csv")
    parser.add_argument(
        "--texture-protocol", type=Path, default=RESULTS / "strict_medium_texture_protocol.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def image_paths() -> list[Path]:
    paths = [
        *DATA.joinpath("images").glob("*.jpg"),
        *DATA.joinpath("images").glob("*.png"),
    ]
    paths = sorted(paths)
    if not paths:
        raise FileNotFoundError(f"No validation images under {DATA / 'images'}")
    return paths


def load_ground_truth(label_path: Path, width: int, height: int):
    boxes = []
    classes = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) < 5:
                continue
            classes.append(int(float(values[0])))
            center_x, center_y, box_w, box_h = (
                float(value) for value in values[1:5]
            )
            boxes.append(
                [
                    (center_x - box_w / 2.0) * width,
                    (center_y - box_h / 2.0) * height,
                    (center_x + box_w / 2.0) * width,
                    (center_y + box_h / 2.0) * height,
                ]
            )
    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(classes, dtype=np.int64),
    )


def integral(values: np.ndarray) -> np.ndarray:
    total = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=np.int64)
    total[1:, 1:] = values.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    return total


def context_scores(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Mean absolute gray-level difference in the background surrounding medium boxes."""
    height, width = image.shape
    scores = np.full(len(boxes), np.nan)
    box_width, box_height = (boxes[:, 2:] - boxes[:, :2]).T
    medium = np.flatnonzero((box_width * box_height >= 32**2) & (box_width * box_height < 64**2))
    if len(medium) == 0:
        return scores

    lower = np.floor(boxes[:, :2]).astype(int).clip((0, 0), (width, height))
    upper = np.ceil(boxes[:, 2:]).astype(int).clip((0, 0), (width, height))
    x1, y1 = lower.T
    x2, y2 = upper.T
    corners = np.zeros((height + 1, width + 1), dtype=np.int32)
    for x, y, sign in ((x1, y1, 1), (x2, y2, 1), (x1, y2, -1), (x2, y1, -1)):
        np.add.at(corners, (y, x), sign)
    background = corners.cumsum(axis=0).cumsum(axis=1)[:-1, :-1] == 0
    # Both pixels in each difference must lie outside all annotated boxes.
    valid_x = background[:, 1:] & background[:, :-1]
    valid_y = background[1:, :] & background[:-1, :]
    count = np.zeros((height, width), dtype=np.uint8)
    count[:, :-1] += valid_x
    count[:-1, :] += valid_y
    gradient = np.zeros((height, width), dtype=np.int16)
    gradient[:, :-1] += np.abs(np.diff(image, axis=1)) * valid_x
    gradient[:-1, :] += np.abs(np.diff(image, axis=0)) * valid_y
    integral_count = integral(count)
    integral_gradient = integral(gradient)
    for index in medium:
        x, y, right, bottom = boxes[index]
        side_x, side_y = box_width[index], box_height[index]
        lo_x, hi_x = max(0, int(np.floor(x - side_x / 2))), min(width, int(np.ceil(right + side_x / 2)))
        lo_y, hi_y = max(0, int(np.floor(y - side_y / 2))), min(height, int(np.ceil(bottom + side_y / 2)))
        # Use edges whose second pixel is also inside the context crop.
        hi_x, hi_y = max(lo_x, hi_x - 1), max(lo_y, hi_y - 1)
        pairs = (
            integral_count[hi_y, hi_x] - integral_count[hi_y, lo_x]
            - integral_count[lo_y, hi_x] + integral_count[lo_y, lo_x]
        )
        if pairs >= MIN_BACKGROUND_PAIRS:
            total = (
                integral_gradient[hi_y, hi_x] - integral_gradient[hi_y, lo_x]
                - integral_gradient[lo_y, hi_x] + integral_gradient[lo_y, lo_x]
            )
            scores[index] = total / pairs
    return scores


def texture_reference(paths: list[Path], output: Path) -> dict[Path, np.ndarray]:
    scores = {}
    medium_count = 0
    for path in paths:
        with Image.open(path) as image:
            boxes, _ = load_ground_truth(path.parent.parent / "labels" / f"{path.stem}.txt", *image.size)
            area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            medium_count += int(np.count_nonzero((area >= 32**2) & (area < 64**2)))
            scores[path] = context_scores(np.asarray(image.convert("L"), dtype=np.int16), boxes)
    values = np.concatenate(list(scores.values()))
    eligible = values[np.isfinite(values)]
    if eligible.size < 3:
        raise ValueError("Insufficient eligible reference boxes for medium-object texture strata")
    boundaries = np.quantile(eligible, (1 / 3, 2 / 3))
    strata = {
        path: np.where(np.isfinite(values), np.digitize(values, boundaries), -1)
        for path, values in scores.items()
    }
    counts = np.bincount(np.digitize(eligible, boundaries), minlength=3)
    payload = {
        "split": "VisDrone validation",
        "original_geometric_box_side_px": [32, 64],
        "context_crop_multiplier": 2,
        "minimum_valid_adjacent_pixel_pairs": MIN_BACKGROUND_PAIRS,
        "tertile_boundaries_gray_levels": boundaries.tolist(),
        "ground_truth_by_stratum": dict(zip(TEXTURE_STRATA, counts.tolist())),
        "ungraded_medium_boxes": medium_count - int(eligible.size),
        "eligible_medium_boxes": int(eligible.size),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(f"Prepared medium-object texture strata: {counts.tolist()}", flush=True)
    return strata


def iou_matrix(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(predictions) == 0 or len(targets) == 0:
        return np.zeros((len(predictions), len(targets)), dtype=np.float32)
    left_top = np.maximum(predictions[:, None, :2], targets[None, :, :2])
    right_bottom = np.minimum(predictions[:, None, 2:], targets[None, :, 2:])
    intersection = np.clip(right_bottom - left_top, 0, None).prod(axis=2)
    prediction_area = np.prod(
        predictions[:, 2:] - predictions[:, :2],
        axis=1,
    )
    target_area = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    union = prediction_area[:, None] + target_area[None, :] - intersection
    return intersection / np.clip(union, 1e-9, None)


def bucket_index(geometric_side: float) -> int:
    for index, (_, lower, upper) in enumerate(BUCKETS):
        if lower <= geometric_side < upper:
            return index
    return len(BUCKETS) - 1


def match_detections(
    prediction_boxes: np.ndarray,
    prediction_classes: np.ndarray,
    prediction_scores: np.ndarray,
    target_boxes: np.ndarray,
    target_classes: np.ndarray,
):
    overlaps = iou_matrix(prediction_boxes, target_boxes)
    if overlaps.size:
        overlaps[
            prediction_classes[:, None] != target_classes[None, :]
        ] = -1.0

    used_targets = np.zeros(len(target_boxes), dtype=bool)
    true_positive_buckets = np.zeros(len(BUCKETS), dtype=np.int64)
    counts = {
        "tp": 0,
        "localization": 0,
        "duplicate": 0,
        "background": 0,
    }

    for prediction_index in np.argsort(-prediction_scores):
        row = overlaps[prediction_index]
        unmatched_row = row.copy()
        unmatched_row[used_targets] = -1.0
        best_unmatched = (
            float(unmatched_row.max()) if unmatched_row.size else -1.0
        )
        if best_unmatched >= MATCH_IOU:
            target_index = int(unmatched_row.argmax())
            used_targets[target_index] = True
            counts["tp"] += 1
            box = target_boxes[target_index]
            side = float(
                np.sqrt(
                    max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
                )
            )
            true_positive_buckets[bucket_index(side)] += 1
        elif best_unmatched >= LOCALIZATION_IOU:
            counts["localization"] += 1
        elif np.any((row >= MATCH_IOU) & used_targets):
            counts["duplicate"] += 1
        else:
            counts["background"] += 1

    return used_targets, true_positive_buckets, counts


def read_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        separator = next((name for name in ("bucket", "stratum") if name in (reader.fieldnames or ())), None)
        if separator is None:
            return {row_key(row) for row in reader}
        groups = {}
        for row in reader:
            groups.setdefault(row_key(row), set()).add(row[separator])
    expected = {name for name, _, _ in BUCKETS} if separator == "bucket" else set(TEXTURE_STRATA)
    return {key for key, buckets in groups.items() if buckets == expected}


def row_key(row: dict) -> tuple[str, str, str]:
    return row["model"], str(row["seed"]), str(row["imgsz"])


def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    retained = []
    key = row_key(rows[0])
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            retained = [row for row in csv.DictReader(stream) if row_key(row) != key]
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(retained)
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def predict_images(model, paths: list[Path], imgsz: int):
    # A file source streams individual batches. A list source loads every image as one batch.
    with TemporaryDirectory(prefix="visdrone-diagnostics-") as directory:
        manifest = Path(directory, "images.txt")
        manifest.write_text("\n".join(str(path) for path in paths) + "\n", encoding="utf-8")
        yield from model.predict(
            source=str(manifest),
            imgsz=imgsz,
            conf=CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,
            batch=1,
            device=0,
            half=False,
            stream=True,
            verbose=False,
            rect=True,
        )


def evaluate_view(model, paths: list[Path], model_name: str, seed: int, imgsz: int, texture: dict):
    ground_truth_buckets = np.zeros(len(BUCKETS), dtype=np.int64)
    true_positive_buckets = np.zeros(len(BUCKETS), dtype=np.int64)
    texture_targets = np.zeros(len(TEXTURE_STRATA), dtype=np.int64)
    texture_hits = np.zeros(len(TEXTURE_STRATA), dtype=np.int64)
    totals = {
        "tp": 0,
        "localization": 0,
        "duplicate": 0,
        "background": 0,
        "fn": 0,
    }

    started = time.perf_counter()
    seen = set()
    for index, result in enumerate(predict_images(model, paths, imgsz), start=1):
        image_path = Path(str(result.path))
        if image_path in seen:
            raise RuntimeError(f"Duplicate diagnostic image: {image_path}")
        seen.add(image_path)
        label_path = Path(
            str(image_path).replace(
                f"{os.sep}images{os.sep}",
                f"{os.sep}labels{os.sep}",
            )
        ).with_suffix(".txt")
        height, width = result.orig_shape
        target_boxes, target_classes = load_ground_truth(
            label_path,
            width,
            height,
        )
        if len(target_boxes):
            for box in target_boxes:
                side = float(
                    np.sqrt(
                        max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
                    )
                )
                ground_truth_buckets[bucket_index(side)] += 1

        boxes = result.boxes
        prediction_boxes = boxes.xyxy.cpu().numpy()
        prediction_classes = boxes.cls.cpu().numpy().astype(np.int64)
        prediction_scores = boxes.conf.cpu().numpy()
        used_targets, image_true_positives, counts = match_detections(
            prediction_boxes,
            prediction_classes,
            prediction_scores,
            target_boxes,
            target_classes,
        )
        grades = texture[image_path]
        if len(grades) != len(used_targets):
            raise RuntimeError(f"Texture and evaluation reference counts differ for {image_path.name}")
        texture_targets += np.bincount(grades[grades >= 0], minlength=len(TEXTURE_STRATA))
        texture_hits += np.bincount(grades[(grades >= 0) & used_targets], minlength=len(TEXTURE_STRATA))
        true_positive_buckets += image_true_positives
        totals["tp"] += counts["tp"]
        totals["localization"] += counts["localization"]
        totals["duplicate"] += counts["duplicate"]
        totals["background"] += counts["background"]
        totals["fn"] += int(np.count_nonzero(~used_targets))

        if index % 100 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"  {model_name} s{seed} {imgsz}: "
                f"{index}/{len(paths)} images, {elapsed:.0f}s",
                flush=True,
            )

    if seen != set(paths):
        raise RuntimeError(f"Diagnostic image coverage mismatch: {len(seen)}/{len(paths)} images")
    total_gt = int(ground_truth_buckets.sum())
    size_rows = []
    for bucket_index_value, (bucket, _, _) in enumerate(BUCKETS):
        gt = int(ground_truth_buckets[bucket_index_value])
        matched = int(true_positive_buckets[bucket_index_value])
        size_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "imgsz": imgsz,
                "bucket": bucket,
                "ground_truth": gt,
                "matched": matched,
                "recall": f"{matched / gt:.6f}" if gt else "",
            }
        )

    denominator = (
        totals["tp"]
        + totals["localization"]
        + totals["duplicate"]
        + totals["background"]
    )
    fn_buckets = ground_truth_buckets - true_positive_buckets
    if total_gt != totals["tp"] + totals["fn"]:
        raise RuntimeError("The detection accounting did not cover every reference box")
    error_row = {
        "model": model_name,
        "seed": seed,
        "imgsz": imgsz,
        "images": len(paths),
        "ground_truth": total_gt,
        **totals,
        "precision": f"{totals['tp'] / max(1, denominator):.6f}",
        "recall": f"{totals['tp'] / max(1, total_gt):.6f}",
        **{
            f"gt_{bucket}": int(value)
            for (bucket, _, _), value in zip(BUCKETS, ground_truth_buckets)
        },
        **{
            f"tp_{bucket}": int(value)
            for (bucket, _, _), value in zip(BUCKETS, true_positive_buckets)
        },
        **{
            f"fn_{bucket}": int(value)
            for (bucket, _, _), value in zip(BUCKETS, fn_buckets)
        },
    }
    texture_rows = [
        {
            "model": model_name, "seed": seed, "imgsz": imgsz, "stratum": label,
            "ground_truth": int(n), "matched": int(hits), "recall": f"{hits / n:.6f}" if n else "",
        }
        for label, n, hits in zip(TEXTURE_STRATA, texture_targets, texture_hits)
    ]
    return size_rows, error_row, texture_rows


def main() -> int:
    args = parse_args()
    paths = image_paths()
    if args.overwrite:
        for path in (args.size_out, args.error_out, args.texture_out):
            path.unlink(missing_ok=True)
    size_done = read_keys(args.size_out)
    error_done = read_keys(args.error_out)
    texture_done = read_keys(args.texture_out)
    texture = texture_reference(paths, args.texture_protocol)

    from ultralytics import YOLO

    for model_name in args.models:
        for seed in args.seeds:
            weight = RUNS / f"{RUN_NAMES[model_name]}_s{seed}" / "weights" / "best.pt"
            if not weight.is_file():
                raise FileNotFoundError(f"Missing diagnostics checkpoint: {weight}")
            pending_views = [
                imgsz
                for imgsz in args.views
                if (
                    (model_name, str(seed), str(imgsz)) not in size_done
                    or (model_name, str(seed), str(imgsz)) not in error_done
                    or (model_name, str(seed), str(imgsz)) not in texture_done
                )
            ]
            if not pending_views:
                print(f"SKIP completed {model_name} seed {seed}", flush=True)
                continue

            print(
                f"LOAD {model_name} seed {seed}: {weight}",
                flush=True,
            )
            model = YOLO(str(weight))
            for imgsz in pending_views:
                started = time.perf_counter()
                size_rows, error_row, texture_rows = evaluate_view(
                    model,
                    paths,
                    model_name,
                    seed,
                    imgsz,
                    texture,
                )
                key = (model_name, str(seed), str(imgsz))
                if key not in size_done:
                    append_rows(args.size_out, SIZE_FIELDS, size_rows)
                    size_done.add(key)
                if key not in error_done:
                    append_rows(args.error_out, ERROR_FIELDS, [error_row])
                    error_done.add(key)
                if key not in texture_done:
                    append_rows(args.texture_out, TEXTURE_FIELDS, texture_rows)
                    texture_done.add(key)
                print(
                    f"DONE {model_name} seed {seed} {imgsz}: "
                    f"P={float(error_row['precision']):.4f} "
                    f"R={float(error_row['recall']):.4f} "
                    f"time={time.perf_counter() - started:.0f}s",
                    flush=True,
                )
            del model
            gc.collect()

            import torch

            torch.cuda.empty_cache()

    print("STRICT DIAGNOSTICS COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
