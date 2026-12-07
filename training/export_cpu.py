"""Export trained OCR models to ONNX, apply INT8 CPU quantization, and benchmark latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from doctr.models import crnn_mobilenet_v3_large, db_mobilenet_v3_large
from onnxruntime.quantization import QuantType, quantize_dynamic

from ocr_engine.detector import create_cpu_session


def export_models(models_dir: Path, checkpoint_path: Path) -> dict[str, Path]:
    """Export DBNet detector and fine-tuned CRNN recognizer to ONNX + INT8 quantized ONNX."""
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Detector export (FP32 ONNX)
    det = db_mobilenet_v3_large(pretrained=True, exportable=True).eval()
    det_onnx = models_dir / "detector.onnx"
    torch.onnx.export(
        det,
        torch.randn(1, 3, 1024, 1024),
        str(det_onnx),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # 2. Recognizer export (FP32 ONNX)
    rec = crnn_mobilenet_v3_large(pretrained=True, exportable=True).eval()
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        rec.load_state_dict(ckpt["state_dict"])
        print(f"Loaded fine-tuned weights from {checkpoint_path}")

    rec_fp32 = models_dir / "recognizer_fp32.onnx"
    torch.onnx.export(
        rec,
        torch.randn(1, 3, 32, 128),
        str(rec_fp32),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # 3. Dynamic INT8 quantization of Recognizer for CPU optimization
    rec_int8 = models_dir / "recognizer_int8.onnx"
    quantize_dynamic(
        model_input=str(rec_fp32),
        model_output=str(rec_int8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm", "LSTM"],
    )

    # Save exact vocabulary used by recognizer
    vocab_path = models_dir / "vocab.txt"
    vocab_path.write_text(rec.vocab, encoding="utf-8")

    return {
        "detector_onnx": det_onnx,
        "recognizer_fp32": rec_fp32,
        "recognizer_int8": rec_int8,
        "vocab": vocab_path,
    }


def benchmark_recognizer_cpu(
    checkpoint_path: Path,
    rec_fp32_path: Path,
    rec_int8_path: Path,
    *,
    batch_size: int = 16,
    warmup: int = 5,
    iters: int = 30,
) -> dict[str, object]:
    """Benchmark PyTorch FP32 vs ONNX FP32 vs ONNX INT8 latency on CPU."""
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rec_pt = crnn_mobilenet_v3_large(pretrained=True, exportable=True).eval()
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        rec_pt.load_state_dict(ckpt["state_dict"])

    sample_np = np.random.randn(batch_size, 3, 32, 128).astype(np.float32)
    sample_pt = torch.from_numpy(sample_np)

    def _time_fn(fn) -> float:
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    with torch.no_grad():
        pt_ms = _time_fn(lambda: rec_pt(sample_pt))

    sess_fp32 = create_cpu_session(str(rec_fp32_path))
    in_fp32 = sess_fp32.get_inputs()[0].name
    onnx_fp32_ms = _time_fn(lambda: sess_fp32.run(None, {in_fp32: sample_np}))

    sess_int8 = create_cpu_session(str(rec_int8_path))
    in_int8 = sess_int8.get_inputs()[0].name
    onnx_int8_ms = _time_fn(lambda: sess_int8.run(None, {in_int8: sample_np}))

    def _size_mb(p: Path) -> float:
        return round(p.stat().st_size / (1024 * 1024), 2)

    return {
        "batch_size": batch_size,
        "pytorch_fp32_median_ms": round(pt_ms, 2),
        "onnx_fp32_median_ms": round(onnx_fp32_ms, 2),
        "onnx_int8_median_ms": round(onnx_int8_ms, 2),
        "speedup_onnx_fp32_vs_pytorch": round(pt_ms / max(onnx_fp32_ms, 1e-6), 2),
        "speedup_onnx_int8_vs_pytorch": round(pt_ms / max(onnx_int8_ms, 1e-6), 2),
        "onnx_fp32_size_mb": _size_mb(rec_fp32_path),
        "onnx_int8_size_mb": _size_mb(rec_int8_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OCR models to ONNX and quantize for CPU")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--checkpoint", default="models/recognizer_best.pt")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)

    paths = export_models(models_dir, ckpt)
    bench = benchmark_recognizer_cpu(ckpt, paths["recognizer_fp32"], paths["recognizer_int8"])

    det_sess = ort.InferenceSession(str(paths["detector_onnx"]), providers=["CPUExecutionProvider"])
    det_in = det_sess.get_inputs()[0].name
    det_sample = np.random.randn(1, 3, 1024, 1024).astype(np.float32)
    t0 = time.perf_counter()
    det_sess.run(None, {det_in: det_sample})
    det_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report = {
        "artifacts": {k: str(v) for k, v in paths.items()},
        "detector_onnx_size_mb": round(paths["detector_onnx"].stat().st_size / (1024 * 1024), 2),
        "detector_single_image_warmup_ms": det_ms,
        "recognizer_benchmark": bench,
    }
    out_path = reports_dir / "cpu_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
