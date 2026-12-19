"""Record optional per-operator GPU attribution for E3 and E4 at batch one."""

from __future__ import annotations

import csv
import gc
import json

import torch

from strict_efficiency import OUT as EFFICIENCY_OUT
from strict_efficiency import RESULTS, RUN_NAMES, RUNS, optional_memory_fits


OUT = RESULTS / "strict_operator_profile.json"
MODELS = ("E3", "E4")
VIEWS = (640, 1280)
WARMUP = 3
REPEATS = 5
OPERATOR_GROUPS = {
    "grid_sampling": (
        "aten::grid_sampler", "aten::grid_sampler_2d", "aten::grid_sampler_3d",
        "aten::cudnn_grid_sampler",
    ),
    "upsampling": (
        "aten::upsample_nearest2d", "aten::_upsample_nearest_exact2d",
        "aten::upsample_bilinear2d", "aten::_upsample_bilinear2d_aa",
        "aten::upsample_bicubic2d", "aten::_upsample_bicubic2d_aa",
    ),
    "pointwise_addition": ("aten::add", "aten::add_", "aten::addcmul", "aten::addcmul_"),
    "explicit_tensor_copy": ("aten::copy_", "aten::_to_copy", "aten::clone", "aten::contiguous"),
}


def event_record(event) -> dict:
    device_time = getattr(event, "self_device_time_total", None)
    if device_time is None:
        device_time = event.self_cuda_time_total
    return {
        "key": event.key,
        "calls_per_forward": event.count / REPEATS,
        "self_cuda_us_per_forward": float(device_time) / REPEATS,
    }


def profile_forward(net, imgsz: int) -> dict:
    value = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32, device="cuda")
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.inference_mode():
        for _ in range(WARMUP):
            net(value)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=activities) as profile:
            for _ in range(REPEATS):
                net(value)
            torch.cuda.synchronize()

    operators = [event_record(event) for event in profile.key_averages() if event.key.startswith("aten::")]
    if not any(item["self_cuda_us_per_forward"] > 0 for item in operators):
        raise RuntimeError("Profiler returned no positive ATen self CUDA times")
    return {
        "operators": sorted(operators, key=lambda item: item["key"]),
        "groups": {
            name: {
                "calls_per_forward": sum(item["calls_per_forward"] for item in operators if item["key"] in keys),
                "self_cuda_us_per_forward": sum(
                    item["self_cuda_us_per_forward"] for item in operators if item["key"] in keys
                ),
            }
            for name, keys in OPERATOR_GROUPS.items()
        },
    }


def measure(model: str, imgsz: int, peak_mb: float) -> dict:
    if not optional_memory_fits(peak_mb, 2):
        return {"status": "skipped", "reason": "Insufficient free GPU memory for profiling"}
    from ultralytics import YOLO

    checkpoint = RUNS / RUN_NAMES[model] / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    detector = YOLO(str(checkpoint))
    net = detector.model.float().eval().cuda().fuse(verbose=False)
    return {"status": "done", **profile_forward(net, imgsz)}


def measured_peaks() -> dict[tuple[str, int], float]:
    if not EFFICIENCY_OUT.is_file():
        return {}
    peaks = {}
    with EFFICIENCY_OUT.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for imgsz in VIEWS:
                peak = row.get(f"peak_gpu_mb_b1_{imgsz}")
                if row["model"] in MODELS and peak:
                    peaks[row["model"], imgsz] = float(peak)
    return peaks


def main() -> None:
    available = torch.cuda.is_available()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    peaks = measured_peaks()
    records = []
    for model in MODELS:
        for imgsz in VIEWS:
            peak = peaks.get((model, imgsz))
            if not available or peak is None:
                reason = "CUDA unavailable" if not available else "Batch-one GPU peak measurement unavailable"
                result = {"status": "skipped", "reason": reason}
            else:
                try:
                    result = measure(model, imgsz, peak)
                except (RuntimeError, AttributeError, ImportError, OSError) as error:
                    result = {"status": "unavailable", "reason": str(error)}
                gc.collect()
                torch.cuda.empty_cache()
            print(f"Operator profile {model} {imgsz}: {result.get('reason', result['status'])}", flush=True)
            records.append({"model": model, "imgsz": imgsz, **result})

    payload = {
        "gpu": torch.cuda.get_device_name(0) if available else None,
        "torch": torch.__version__,
        "seed": 0,
        "batch": 1,
        "precision": "FP32 with TF32 disabled",
        "warmup_forwards": WARMUP,
        "profiled_forwards": REPEATS,
        "method": "PyTorch profiler self CUDA time attributed to exact ATen operator keys",
        "scope": "Operator attribution from profiled runs only. Groups do not reconstruct unprofiled latency.",
        "operator_groups": OPERATOR_GROUPS,
        "views": records,
    }
    temporary = OUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(OUT)


if __name__ == "__main__":
    main()
