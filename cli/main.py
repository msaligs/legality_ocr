"""CLI entry point for `./textrecognizer <image.png>`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ocr_engine import EngineConfig, OCREngine, PreprocessConfig, RedactorConfig


def _default_models_dir() -> Path:
    env_dir = os.environ.get("OCR_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "models"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="textrecognizer",
        description="Detect, transcribe, and redact text in PNG images on CPU.",
    )
    parser.add_argument("image", help="Path to input PNG image (e.g., image.png)")
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Directory to write <stem>_text.json and <stem>_redacted.png (defaults to input image directory)",
    )
    parser.add_argument(
        "--models-dir",
        default=str(_default_models_dir()),
        help="Directory containing exported ONNX models and vocab.txt",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Preprocessing scale factor (default: 1.0)")
    parser.add_argument("--grayscale", action="store_true", help="Convert image to grayscale before OCR")
    parser.add_argument("--sharpen", action="store_true", help="Apply unsharp masking before OCR")
    parser.add_argument("--sharpen-strength", type=float, default=1.0, help="Sharpening strength (default: 1.0)")
    parser.add_argument("--denoise", action="store_true", help="Apply bilateral denoising before OCR")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE contrast enhancement before OCR")
    parser.add_argument(
        "--inpaint-method",
        choices=["telea", "ns"],
        default="telea",
        help="OpenCV inpainting algorithm for redaction (default: telea)",
    )
    parser.add_argument("--inpaint-radius", type=int, default=3, help="Inpainting radius in pixels (default: 3)")
    parser.add_argument("--dilate-pixels", type=int, default=3, help="Mask dilation before inpainting (default: 3)")
    parser.add_argument("--no-quantized", action="store_true", help="Use FP32 ONNX recognizer instead of INT8")
    parser.add_argument("--preserve-case", action="store_true", help="Keep mixed-case output instead of uppercase")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    preprocess_cfg = PreprocessConfig(
        scale=args.scale,
        grayscale=args.grayscale,
        sharpen=args.sharpen,
        sharpen_strength=args.sharpen_strength,
        denoise=args.denoise,
        clahe=args.clahe,
    )
    redactor_cfg = RedactorConfig(
        method=args.inpaint_method,
        inpaint_radius=args.inpaint_radius,
        dilate_pixels=args.dilate_pixels,
    )
    engine_cfg = EngineConfig.from_models_dir(
        args.models_dir,
        quantized_recognizer=not args.no_quantized,
        preprocess=preprocess_cfg,
        redactor=redactor_cfg,
    )
    if args.preserve_case:
        engine_cfg.recognizer.uppercase_output = False

    engine = OCREngine(engine_cfg)
    json_path, redacted_path, result = engine.process_file(args.image, output_dir=args.output_dir)

    print(f"Detected words: {len(result.words)}")
    print(f"JSON output:    {json_path}")
    print(f"Redacted image: {redacted_path}")
    print(f"Timings (ms):   {result.timings_ms}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
