"""Measure parameters, FLOPs, GPU forward latency and throughput.

These timings cover network forward execution only. They do not include image
decoding, host-to-device transfer, non-maximum suppression, post-processing or
UAV deployment overhead.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch


ROOT = Path("/root/autodl-tmp/visdrone")
RUNS = ROOT / "runs" / "visdrone"
RESULTS = ROOT / "results"
OUT = RESULTS / "strict_efficiency.csv"
ENVIRONMENT = RESULTS / "strict_efficiency_environment.json"
RUN_NAMES = {
    "E0": "vd_ms_e0_s0",
    "E1": "vd_ms_e1_s0",
    "E2": "vd_ms_e2_s0",
    "E3": "vd_ms_e3_s0",
    "E4": "vd_ms_sgpca_s0",
}
ROUNDS = 3
WARMUP = 30
BATCH_ONE_FORWARDS = 200
BATCHED_FORWARDS = 100
BATCH_CANDIDATES = (8, 4, 2)
GRAPH_STREAM_WARMUP = 3
GRAPH_REPLAYS = 200
MIB = 1024**2

FIELDS = [
    "model",
    "params_M",
    "gflops_640",
    "gflops_1280",
    "latency_ms_b1_640",
    "latency_p95_ms_b1_640",
    "fps_b1_640",
    "latency_ms_b1_1280",
    "latency_p95_ms_b1_1280",
    "fps_b1_1280",
    "graph_latency_ms_b1_640",
    "graph_fps_b1_640",
    "batch_size_b640",
    "latency_ms_b640_batch",
    "throughput_img_s_b640_batch",
    "peak_gpu_mb_b1_640",
    "peak_gpu_mb_b1_1280",
    "peak_gpu_mb_b640_batch",
    "weight_MB",
    "gflops_source",
]


def get_flops(net, imgsz: int) -> tuple[float | None, str]:
    try:
        input_tensor = torch.randn(1, 3, imgsz, imgsz, device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                with_flops=True,
            ) as profile:
                net(input_tensor)
        total = sum(
            int(getattr(event, "flops", 0) or 0)
            for event in profile.key_averages()
        )
        if total:
            return total / 1e9, "torch.profiler"
    except (RuntimeError, AttributeError) as error:
        print(f"FLOP counting unavailable at {imgsz}: {error}", flush=True)
    return None, "unavailable"


def timed_forward(net, batch: int, imgsz: int) -> tuple[list[float], float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    input_tensor = torch.randn(
        batch,
        3,
        imgsz,
        imgsz,
        device="cuda",
        dtype=torch.float32,
    )
    per_forward = batch == 1
    pair_count = BATCH_ONE_FORWARDS if per_forward else 1
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(pair_count)
    ]
    latencies = []
    with torch.inference_mode():
        # CUDA events initialize on their first record. Keep allocation out of each timing window.
        for start, end in events:
            start.record()
            end.record()
        for _ in range(ROUNDS):
            for _ in range(WARMUP):
                net(input_tensor)
            torch.cuda.synchronize()

            if per_forward:
                for start, end in events:
                    start.record()
                    net(input_tensor)
                    end.record()
                torch.cuda.synchronize()
                latencies.extend(start.elapsed_time(end) for start, end in events)
            else:
                start, end = events[0]
                start.record()
                for _ in range(BATCHED_FORWARDS):
                    net(input_tensor)
                end.record()
                torch.cuda.synchronize()
                latencies.append(start.elapsed_time(end) / BATCHED_FORWARDS)
    peak_mb = torch.cuda.max_memory_allocated() / MIB
    del input_tensor
    torch.cuda.empty_cache()
    return latencies, peak_mb


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def optional_memory_fits(peak_mb: float, multiplier: int) -> bool:
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    live_bytes = torch.cuda.memory_allocated()
    extra_bytes = max(0, peak_mb * MIB - live_bytes)
    return free_bytes >= extra_bytes * multiplier * 1.25 + 256 * MIB


def batched_forward(net, peak_mb: float) -> tuple[int | None, float | None, float | None]:
    for batch in BATCH_CANDIDATES:
        if not optional_memory_fits(peak_mb, batch):
            print(f"Skipping optional batch {batch} at 640: insufficient GPU headroom", flush=True)
            continue
        try:
            latencies, peak = timed_forward(net, batch, 640)
            return batch, statistics.median(latencies), peak
        except torch.OutOfMemoryError:
            print(f"Optional batch {batch} at 640 ran out of GPU memory", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return None, None, None


def graph_latency(net, peak_mb: float) -> float | None:
    """Mean replay time for one captured batch-one 640 FP32 forward."""
    if not optional_memory_fits(peak_mb, 2):
        print("Skipping CUDA Graph capture: insufficient GPU headroom", flush=True)
        return None
    input_tensor = graph = static_output = None
    try:
        input_tensor = torch.randn(1, 3, 640, 640, device="cuda", dtype=torch.float32)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(GRAPH_STREAM_WARMUP):
                    net(input_tensor)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                static_output = net(input_tensor)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            end.record()
            for _ in range(WARMUP):
                graph.replay()
            torch.cuda.synchronize()
            start.record()
            for _ in range(GRAPH_REPLAYS):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / GRAPH_REPLAYS
    except RuntimeError as error:
        print(f"CUDA Graph capture unavailable: {error}", flush=True)
        return None
    finally:
        del static_output, graph, input_tensor
        torch.cuda.empty_cache()


def required_batch_one(net, model_name: str, imgsz: int) -> tuple[list[float], float]:
    try:
        return timed_forward(net, 1, imgsz)
    except RuntimeError as error:
        raise RuntimeError(f"{model_name}: batch-one FP32 forward at {imgsz} failed") from error


def write_environment(resuming: bool = False) -> None:
    protocol = {
        "timing_rounds": ROUNDS,
        "warmup_iterations_per_round": WARMUP,
        "batch_one_forwards_per_round": BATCH_ONE_FORWARDS,
        "batch_one_input_sizes_px": [640, 1280],
        "batched_forwards_per_round": BATCHED_FORWARDS,
        "batched_input_size_px": 640,
        "batched_candidates": list(BATCH_CANDIDATES),
        "batch_one_summary": "median and p95 over individually timed forwards across all rounds",
        "batch_summary": "median of CUDA-event loop throughput over all rounds",
        "cuda_graph_capture_sessions": 1,
        "cuda_graph_input_size_px": 640,
        "cuda_graph_stream_warmup_forwards": GRAPH_STREAM_WARMUP,
        "cuda_graph_warmup_replays": WARMUP,
        "cuda_graph_measured_replays": GRAPH_REPLAYS,
        "cuda_graph_summary": "mean CUDA-event loop time per replay",
    }
    payload = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "warmup_iterations": WARMUP,
        "measured_iterations": BATCH_ONE_FORWARDS,
        **protocol,
        "timing_scope": "GPU network forward only",
        "timestamp_epoch": time.time(),
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        payload.update(
            {
                "gpu_total_memory_GiB": properties.total_memory / (1024.0**3),
                "gpu_compute_capability": (
                    f"{properties.major}.{properties.minor}"
                ),
            }
        )
    if resuming:
        if not ENVIRONMENT.is_file():
            raise RuntimeError("Existing efficiency rows have no matching protocol metadata")
        previous = json.loads(ENVIRONMENT.read_text(encoding="utf-8"))
        compared_fields = [
            *protocol, "gpu", "torch", "cuda_runtime", "cudnn", "cudnn_benchmark",
            "cudnn_allow_tf32", "matmul_allow_tf32",
        ]
        mismatches = [key for key in compared_fields if previous.get(key) != payload[key]]
        if mismatches:
            raise RuntimeError(f"Existing efficiency rows use a different protocol: {', '.join(mismatches)}")
        return
    temporary = ENVIRONMENT.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(ENVIRONMENT)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the efficiency protocol")
    # Avoid workspace spikes from per-shape convolution algorithm searches.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from ultralytics import YOLO

    exists = OUT.is_file() and OUT.stat().st_size > 0
    write_environment(resuming=exists)
    completed = set()
    if exists:
        with OUT.open(newline="", encoding="utf-8") as stream:
            completed = {
                row["model"] for row in csv.DictReader(stream)
            }

    with OUT.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()

        for model_name, run_name in RUN_NAMES.items():
            if model_name in completed:
                print(f"SKIP completed {model_name}", flush=True)
                continue
            weight = RUNS / run_name / "weights" / "best.pt"
            if not weight.is_file():
                raise FileNotFoundError(f"Missing efficiency checkpoint: {weight}")

            print(f"MEASURE {model_name}: {weight}", flush=True)
            model = YOLO(str(weight))
            net = model.model.float().eval().cuda().fuse(verbose=False)
            params_m = sum(p.numel() for p in net.parameters()) / 1e6
            lat_640, peak_640 = required_batch_one(net, model_name, 640)
            lat_1280, peak_1280 = required_batch_one(net, model_name, 1280)
            batch, batch_ms, batch_peak = batched_forward(net, peak_640)
            graph_ms = graph_latency(net, peak_640)
            gflops_640, source_640 = get_flops(net, 640)
            torch.cuda.empty_cache()
            gflops_1280, source_1280 = get_flops(net, 1280)
            source = (
                source_640
                if source_640 == source_1280
                else f"640:{source_640};1280:{source_1280}"
            )

            median_640 = statistics.median(lat_640)
            median_1280 = statistics.median(lat_1280)
            row = {
                "model": model_name,
                "params_M": f"{params_m:.4f}",
                "gflops_640": (
                    f"{gflops_640:.4f}" if gflops_640 is not None else ""
                ),
                "gflops_1280": (
                    f"{gflops_1280:.4f}"
                    if gflops_1280 is not None
                    else ""
                ),
                "latency_ms_b1_640": f"{median_640:.3f}",
                "latency_p95_ms_b1_640": (
                    f"{percentile(lat_640, 0.95):.3f}"
                ),
                "fps_b1_640": f"{1000.0 / median_640:.2f}",
                "latency_ms_b1_1280": f"{median_1280:.3f}",
                "latency_p95_ms_b1_1280": (
                    f"{percentile(lat_1280, 0.95):.3f}"
                ),
                "fps_b1_1280": f"{1000.0 / median_1280:.2f}",
                "graph_latency_ms_b1_640": f"{graph_ms:.3f}" if graph_ms else "",
                "graph_fps_b1_640": f"{1000.0 / graph_ms:.2f}" if graph_ms else "",
                "batch_size_b640": str(batch) if batch is not None else "",
                "latency_ms_b640_batch": f"{batch_ms:.3f}" if batch_ms is not None else "",
                "throughput_img_s_b640_batch": (
                    f"{batch * 1000.0 / batch_ms:.2f}" if batch is not None and batch_ms else ""
                ),
                "peak_gpu_mb_b1_640": f"{peak_640:.1f}",
                "peak_gpu_mb_b1_1280": f"{peak_1280:.1f}",
                "peak_gpu_mb_b640_batch": f"{batch_peak:.1f}" if batch_peak is not None else "",
                "weight_MB": f"{weight.stat().st_size / (1024.0**2):.2f}",
                "gflops_source": source,
            }
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
            throughput = (
                f"b{batch}-640={row['throughput_img_s_b640_batch']} img/s"
                if batch is not None else "batch throughput unavailable"
            )
            print(
                f"DONE {model_name}: params={params_m:.3f}M "
                f"b1-640={row['fps_b1_640']} img/s "
                f"b1-1280={row['fps_b1_1280']} img/s "
                f"{throughput}",
                flush=True,
            )
            del model, net
            gc.collect()
            torch.cuda.empty_cache()

    print("STRICT EFFICIENCY COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
