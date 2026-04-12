"""Convert ONNX models to TensorRT engines with FP16/INT8 quantization.

Benchmarks inference speed and accuracy before/after conversion.

Usage:
    python lab/sim2real/convert_tensorrt.py \
        --perception-model output/models/perception.onnx \
        --navigation-model output/models/navigation.onnx \
        --precision fp16 \
        --output-dir output/tensorrt/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TensorRT helpers – imported lazily so the script can be parsed without GPU
# ---------------------------------------------------------------------------

_trt = None
_cuda = None


def _import_tensorrt():
    """Lazy-import tensorrt and pycuda so module-level import succeeds on CPU."""
    global _trt, _cuda
    if _trt is None:
        try:
            import tensorrt as trt  # type: ignore[import-untyped]
            import pycuda.driver as cuda  # type: ignore[import-untyped]
            import pycuda.autoinit  # noqa: F401  # type: ignore[import-untyped]

            _trt = trt
            _cuda = cuda
        except ImportError as exc:
            logger.error(
                "tensorrt / pycuda not installed. "
                "Install with: pip install tensorrt pycuda"
            )
            raise SystemExit(1) from exc
    return _trt, _cuda


# ---------------------------------------------------------------------------
# INT8 Calibrator
# ---------------------------------------------------------------------------


class Int8Calibrator:
    """INT8 calibration using a directory of .npy calibration images."""

    def __init__(
        self,
        calibration_dir: str,
        input_shape: tuple,
        batch_size: int = 8,
        cache_file: str = "calibration.cache",
    ) -> None:
        trt, cuda = _import_tensorrt()

        self.batch_size = batch_size
        self.cache_file = cache_file
        self.input_shape = input_shape

        # Load calibration data -------------------------------------------------
        cal_path = Path(calibration_dir)
        self.data: List[np.ndarray] = []

        npy_files = sorted(cal_path.glob("*.npy"))
        if not npy_files:
            logger.warning(
                "No .npy files found in %s – attempting to download from S3",
                calibration_dir,
            )
            self._download_calibration_from_s3(calibration_dir)
            npy_files = sorted(cal_path.glob("*.npy"))

        for f in npy_files:
            arr = np.load(str(f)).astype(np.float32)
            self.data.append(arr)

        if not self.data:
            raise FileNotFoundError(
                f"No calibration data found in {calibration_dir}"
            )

        logger.info("Loaded %d calibration samples", len(self.data))
        self.current_index = 0

        # Allocate device memory for one batch ----------------------------------
        elem_bytes = int(np.prod(input_shape)) * 4  # float32
        self.device_input = cuda.mem_alloc(batch_size * elem_bytes)

    # -- S3 download helper ----------------------------------------------------

    @staticmethod
    def _download_calibration_from_s3(local_dir: str) -> None:
        """Download calibration images from the workshop S3 bucket."""
        try:
            import boto3

            s3 = boto3.client("s3")
            bucket = "pai-workshop"
            prefix = "calibration/"

            paginator = s3.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=bucket, Prefix=prefix)

            os.makedirs(local_dir, exist_ok=True)

            for page in pages:
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.endswith(".npy"):
                        dest = os.path.join(local_dir, os.path.basename(key))
                        logger.info("Downloading s3://%s/%s -> %s", bucket, key, dest)
                        s3.download_file(bucket, key, dest)
        except Exception:
            logger.exception("Failed to download calibration data from S3")

    # -- IInt8EntropyCalibrator2 interface -------------------------------------

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_batch(self, names: Sequence[str]) -> Optional[List[int]]:
        _, cuda = _import_tensorrt()

        if self.current_index >= len(self.data):
            return None

        batch_end = min(self.current_index + self.batch_size, len(self.data))
        batch = np.stack(self.data[self.current_index : batch_end])
        if len(batch) < self.batch_size:
            pad = np.zeros(
                (self.batch_size - len(batch), *self.input_shape),
                dtype=np.float32,
            )
            batch = np.concatenate([batch, pad])

        cuda.memcpy_htod(self.device_input, batch.ravel())
        self.current_index = batch_end
        return [int(self.device_input)]

    def read_calibration_cache(self) -> Optional[bytes]:
        if os.path.isfile(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        with open(self.cache_file, "wb") as f:
            f.write(cache)


# ---------------------------------------------------------------------------
# Engine builder
# ---------------------------------------------------------------------------


def build_engine(
    onnx_path: str,
    output_path: str,
    precision: str = "fp16",
    calibrator: Optional[Int8Calibrator] = None,
    workspace_gib: int = 4,
) -> str:
    """Build a TensorRT engine from an ONNX model.

    Args:
        onnx_path: Path to the input ONNX model.
        output_path: Destination path for the serialised engine.
        precision: ``fp16`` or ``int8``.
        calibrator: Required when *precision* is ``int8``.
        workspace_gib: Maximum GPU workspace in GiB.

    Returns:
        The *output_path* on success.
    """
    trt, _ = _import_tensorrt()

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    builder = trt.Builder(TRT_LOGGER)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    logger.info("Parsing ONNX model: %s", onnx_path)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("ONNX parse error: %s", parser.get_error(i))
            raise RuntimeError(f"Failed to parse {onnx_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gib * (1 << 30)
    )

    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            logger.warning("Platform does not have native FP16 – engine may be slow")
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("Building FP16 engine")
    elif precision == "int8":
        if calibrator is None:
            raise ValueError("INT8 precision requires a calibrator")
        if not builder.platform_has_fast_int8:
            logger.warning("Platform does not have native INT8")
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)  # fallback layers
        config.int8_calibrator = calibrator
        logger.info("Building INT8 engine (with FP16 fallback)")
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    # Build serialised engine --------------------------------------------------
    logger.info("Building engine – this may take several minutes ...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Engine build failed")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(serialized_engine)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    logger.info("Engine saved: %s (%.1f MiB)", output_path, size_mb)
    return output_path


# ---------------------------------------------------------------------------
# TensorRT inference helper
# ---------------------------------------------------------------------------


def _load_engine_and_context(engine_path: str):
    """Deserialise a TensorRT engine and create an execution context."""
    trt, cuda = _import_tensorrt()

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(TRT_LOGGER)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()
    return engine, context


def _infer_trt(engine, context, input_data: np.ndarray) -> np.ndarray:
    """Run a single synchronous inference with *engine* / *context*."""
    _, cuda = _import_tensorrt()

    input_data = np.ascontiguousarray(input_data.astype(np.float32))

    # Allocate device memory
    d_input = cuda.mem_alloc(input_data.nbytes)

    # Determine output shape from engine binding
    output_shape = engine.get_binding_shape(1)
    output_data = np.empty(output_shape, dtype=np.float32)
    d_output = cuda.mem_alloc(output_data.nbytes)

    stream = cuda.Stream()

    cuda.memcpy_htod_async(d_input, input_data, stream)
    context.execute_async_v2(
        bindings=[int(d_input), int(d_output)], stream_handle=stream.handle
    )
    cuda.memcpy_dtoh_async(output_data, d_output, stream)
    stream.synchronize()

    return output_data


# ---------------------------------------------------------------------------
# ONNX Runtime inference helper
# ---------------------------------------------------------------------------


def _infer_onnx(onnx_path: str, input_data: np.ndarray) -> np.ndarray:
    """Run inference with ONNX Runtime."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    result = sess.run(None, {input_name: input_data.astype(np.float32)})
    return result[0]


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------


@dataclass
class LatencyStats:
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    fps: float = 0.0


def benchmark_engine(
    engine_path: str,
    input_shape: tuple,
    iterations: int = 1000,
    warmup: int = 50,
) -> LatencyStats:
    """Measure latency and throughput of a TensorRT engine."""
    _, cuda = _import_tensorrt()

    engine, context = _load_engine_and_context(engine_path)
    dummy = np.random.randn(*input_shape).astype(np.float32)

    # Warm-up
    for _ in range(warmup):
        _infer_trt(engine, context, dummy)

    latencies: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _infer_trt(engine, context, dummy)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    stats = LatencyStats(
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        fps=1000.0 / float(np.mean(arr)),
    )
    logger.info(
        "TRT  mean=%.2f ms  p50=%.2f  p95=%.2f  p99=%.2f  FPS=%.1f",
        stats.mean_ms,
        stats.p50_ms,
        stats.p95_ms,
        stats.p99_ms,
        stats.fps,
    )
    return stats


def benchmark_onnx(
    onnx_path: str,
    input_shape: tuple,
    iterations: int = 1000,
    warmup: int = 50,
) -> LatencyStats:
    """Measure latency and throughput of an ONNX Runtime session."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: dummy})

    latencies: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    stats = LatencyStats(
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        fps=1000.0 / float(np.mean(arr)),
    )
    logger.info(
        "ONNX mean=%.2f ms  p50=%.2f  p95=%.2f  p99=%.2f  FPS=%.1f",
        stats.mean_ms,
        stats.p50_ms,
        stats.p95_ms,
        stats.p99_ms,
        stats.fps,
    )
    return stats


# ---------------------------------------------------------------------------
# Accuracy comparison
# ---------------------------------------------------------------------------


def compute_perception_mAP(detections: np.ndarray, ground_truth: np.ndarray) -> float:
    """Simplified mean-Average-Precision for bounding-box detections.

    Both inputs are ``(N, 6)`` arrays: ``[x1, y1, x2, y2, class_id, score]``.
    Returns a float in [0, 1].
    """
    if detections.size == 0 or ground_truth.size == 0:
        return 0.0

    # Sort by score descending
    order = np.argsort(-detections[:, 5])
    detections = detections[order]

    num_gt = len(ground_truth)
    matched = np.zeros(num_gt, dtype=bool)
    tp = np.zeros(len(detections))
    fp = np.zeros(len(detections))

    for i, det in enumerate(detections):
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(ground_truth):
            if matched[j] or det[4] != gt[4]:
                continue
            iou = _iou(det[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= 0.5 and best_j >= 0:
            tp[i] = 1
            matched[best_j] = True
        else:
            fp[i] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    precision = cum_tp / (cum_tp + cum_fp + 1e-8)
    recall = cum_tp / (num_gt + 1e-8)

    # 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        mask = recall >= t
        ap += np.max(precision[mask]) / 11.0 if mask.any() else 0.0
    return float(ap)


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes ``[x1, y1, x2, y2]``."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-8)


def compare_accuracy(
    onnx_path: str,
    engine_path: str,
    test_images_dir: str,
    model_type: str = "perception",
) -> Dict[str, float]:
    """Run both ONNX and TensorRT on the same test images and compare.

    Args:
        onnx_path: Path to the ONNX model.
        engine_path: Path to the TensorRT engine.
        test_images_dir: Directory with ``*.npy`` test images.
        model_type: ``perception`` (mAP diff) or ``navigation`` (action diff).

    Returns:
        Dict with ``onnx_metric``, ``trt_metric``, ``diff``.
    """
    engine, context = _load_engine_and_context(engine_path)

    test_files = sorted(Path(test_images_dir).glob("*.npy"))
    if not test_files:
        logger.warning("No test images found in %s", test_images_dir)
        return {"onnx_metric": 0.0, "trt_metric": 0.0, "diff": 0.0}

    onnx_outputs: List[np.ndarray] = []
    trt_outputs: List[np.ndarray] = []

    for fp in test_files:
        img = np.load(str(fp)).astype(np.float32)
        onnx_out = _infer_onnx(onnx_path, img)
        trt_out = _infer_trt(engine, context, img)
        onnx_outputs.append(onnx_out)
        trt_outputs.append(trt_out)

    if model_type == "perception":
        # Treat outputs as detection arrays – compute mAP against ONNX as GT
        onnx_map_values: List[float] = []
        trt_map_values: List[float] = []
        for onnx_det, trt_det in zip(onnx_outputs, trt_outputs):
            onnx_map_values.append(
                compute_perception_mAP(onnx_det, onnx_det)
            )  # self = 1.0
            trt_map_values.append(compute_perception_mAP(trt_det, onnx_det))

        onnx_metric = float(np.mean(onnx_map_values))
        trt_metric = float(np.mean(trt_map_values))
    else:
        # Navigation: mean absolute action difference
        diffs = [
            float(np.mean(np.abs(o - t)))
            for o, t in zip(onnx_outputs, trt_outputs)
        ]
        onnx_metric = 0.0  # reference
        trt_metric = float(np.mean(diffs))

    return {
        "onnx_metric": round(onnx_metric, 4),
        "trt_metric": round(trt_metric, 4),
        "diff": round(abs(onnx_metric - trt_metric), 4),
    }


# ---------------------------------------------------------------------------
# Conversion pipeline for a single model
# ---------------------------------------------------------------------------


def convert_and_benchmark(
    onnx_path: str,
    output_dir: str,
    model_name: str,
    precision: str,
    calibration_dir: Optional[str],
    benchmark_iterations: int,
    test_images_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert one ONNX model, benchmark, and optionally compare accuracy."""
    import onnxruntime as ort  # type: ignore[import-untyped]

    # Determine input shape from ONNX ----------------------------------------
    sess = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )
    input_meta = sess.get_inputs()[0]
    input_shape = tuple(
        d if isinstance(d, int) else 1 for d in input_meta.shape
    )
    logger.info(
        "Model %s – input %s shape %s", model_name, input_meta.name, input_shape
    )

    # Build engine ------------------------------------------------------------
    engine_path = os.path.join(output_dir, f"{model_name}_{precision}.engine")

    calibrator = None
    if precision == "int8":
        if not calibration_dir:
            raise ValueError("--calibration-data required for INT8 precision")
        calibrator = Int8Calibrator(
            calibration_dir=calibration_dir,
            input_shape=input_shape[1:],  # exclude batch
            cache_file=os.path.join(output_dir, f"{model_name}_calib.cache"),
        )

    build_engine(
        onnx_path=onnx_path,
        output_path=engine_path,
        precision=precision,
        calibrator=calibrator,
    )

    # Benchmark ---------------------------------------------------------------
    onnx_stats = benchmark_onnx(onnx_path, input_shape, benchmark_iterations)
    trt_stats = benchmark_engine(engine_path, input_shape, benchmark_iterations)

    speedup = onnx_stats.mean_ms / trt_stats.mean_ms if trt_stats.mean_ms > 0 else 0

    result: Dict[str, Any] = {
        "onnx": {
            "latency_ms": round(onnx_stats.mean_ms, 2),
            "p50_ms": round(onnx_stats.p50_ms, 2),
            "p95_ms": round(onnx_stats.p95_ms, 2),
            "p99_ms": round(onnx_stats.p99_ms, 2),
            "fps": round(onnx_stats.fps, 1),
        },
        f"tensorrt_{precision}": {
            "latency_ms": round(trt_stats.mean_ms, 2),
            "p50_ms": round(trt_stats.p50_ms, 2),
            "p95_ms": round(trt_stats.p95_ms, 2),
            "p99_ms": round(trt_stats.p99_ms, 2),
            "fps": round(trt_stats.fps, 1),
        },
        "speedup": f"{speedup:.1f}x",
    }

    # Accuracy comparison (optional) ------------------------------------------
    if test_images_dir and os.path.isdir(test_images_dir):
        model_type = "perception" if "percep" in model_name.lower() else "navigation"
        acc = compare_accuracy(onnx_path, engine_path, test_images_dir, model_type)
        result["onnx"]["mAP" if model_type == "perception" else "action_diff"] = (
            acc["onnx_metric"]
        )
        result[f"tensorrt_{precision}"][
            "mAP" if model_type == "perception" else "action_diff"
        ] = acc["trt_metric"]
        result["accuracy_diff"] = acc["diff"]

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ONNX models to TensorRT engines and benchmark."
    )
    parser.add_argument(
        "--perception-model",
        type=str,
        default=None,
        help="Path to perception ONNX model",
    )
    parser.add_argument(
        "--navigation-model",
        type=str,
        default=None,
        help="Path to navigation ONNX model",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "int8"],
        default="fp16",
        help="TensorRT precision mode (default: fp16)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/tensorrt/",
        help="Directory to save TensorRT engines",
    )
    parser.add_argument(
        "--calibration-data",
        type=str,
        default=None,
        help="Directory with calibration .npy files (required for int8)",
    )
    parser.add_argument(
        "--benchmark-iterations",
        type=int,
        default=1000,
        help="Number of benchmark iterations (default: 1000)",
    )
    parser.add_argument(
        "--test-images",
        type=str,
        default=None,
        help="Directory with test .npy images for accuracy comparison",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)

    if not args.perception_model and not args.navigation_model:
        logger.error("Provide at least one of --perception-model or --navigation-model")
        sys.exit(1)

    _import_tensorrt()  # fail fast if not available

    os.makedirs(args.output_dir, exist_ok=True)
    results: Dict[str, Any] = {}

    # -- Perception model ------------------------------------------------------
    if args.perception_model:
        logger.info("=== Perception Model ===")
        results["perception"] = convert_and_benchmark(
            onnx_path=args.perception_model,
            output_dir=args.output_dir,
            model_name="perception",
            precision=args.precision,
            calibration_dir=args.calibration_data,
            benchmark_iterations=args.benchmark_iterations,
            test_images_dir=args.test_images,
        )

    # -- Navigation model ------------------------------------------------------
    if args.navigation_model:
        logger.info("=== Navigation Model ===")
        results["navigation"] = convert_and_benchmark(
            onnx_path=args.navigation_model,
            output_dir=args.output_dir,
            model_name="navigation",
            precision=args.precision,
            calibration_dir=args.calibration_data,
            benchmark_iterations=args.benchmark_iterations,
            test_images_dir=args.test_images,
        )

    # -- Save results ----------------------------------------------------------
    results_path = os.path.join(args.output_dir, "benchmark_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Results saved to %s", results_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
