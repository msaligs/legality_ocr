"""Core configuration dataclasses for the OCR & text redaction engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

DEFAULT_DETECTOR_MEAN = (0.798, 0.785, 0.772)
DEFAULT_DETECTOR_STD = (0.264, 0.2749, 0.287)
DEFAULT_RECOGNIZER_MEAN = (0.694, 0.695, 0.693)
DEFAULT_RECOGNIZER_STD = (0.299, 0.296, 0.301)

DOCTR_DEFAULT_VOCAB = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~°£€¥¢฿àâéèêëîïôùûüçÀÂÉÈÊËÎÏÔÙÛÜÇ"
)


@dataclass(slots=True)
class PreprocessConfig:
    """Extensible image preprocessing configuration.

    Attributes:
        scale: Uniform scaling factor applied to the image before detection/recognition.
        grayscale: Convert image to grayscale (replicated to 3 channels for model parity).
        sharpen: Apply unsharp masking to enhance character edges.
        sharpen_strength: Strength multiplier for unsharp masking when ``sharpen=True``.
        denoise: Apply fast edge-preserving denoising before OCR.
        clahe: Apply adaptive histogram equalization (CLAHE) on luminance.
        steps: Explicit ordered pipeline of step names to execute. When ``None``,
            enabled steps run in default order: ``("scale", "denoise", "grayscale", "clahe", "sharpen")``.
    """

    scale: float = 1.0
    grayscale: bool = False
    sharpen: bool = False
    sharpen_strength: float = 1.0
    denoise: bool = False
    clahe: bool = False
    steps: tuple[str, ...] | None = None


@dataclass(slots=True)
class DetectorConfig:
    """Configuration for the CPU ONNX text detector (DBNet)."""

    model_path: str
    input_size: tuple[int, int] = (1024, 1024)
    bin_thresh: float = 0.3
    box_thresh: float = 0.15
    unclip_ratio: float = 1.5
    min_box_size: int = 2
    mean: tuple[float, float, float] = DEFAULT_DETECTOR_MEAN
    std: tuple[float, float, float] = DEFAULT_DETECTOR_STD
    num_threads: int = 0


@dataclass(slots=True)
class RecognizerConfig:
    """Configuration for the CPU ONNX text recognizer (CRNN)."""

    model_path: str
    vocab: str = DOCTR_DEFAULT_VOCAB
    input_shape: tuple[int, int] = (32, 128)
    mean: tuple[float, float, float] = DEFAULT_RECOGNIZER_MEAN
    std: tuple[float, float, float] = DEFAULT_RECOGNIZER_STD
    batch_size: int = 32
    uppercase_output: bool = True
    alphanumeric_only: bool = False
    num_threads: int = 0


@dataclass(slots=True)
class RedactorConfig:
    """Configuration for inpainting-based text redaction."""

    method: Literal["telea", "ns"] = "telea"
    inpaint_radius: int = 3
    dilate_pixels: int = 3


@dataclass(slots=True)
class EngineConfig:
    """Top-level configuration aggregating all OCR engine components."""

    detector: DetectorConfig
    recognizer: RecognizerConfig
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    redactor: RedactorConfig = field(default_factory=RedactorConfig)

    @classmethod
    def from_models_dir(
        cls,
        models_dir: str | Path = "models",
        *,
        quantized_recognizer: bool = True,
        preprocess: PreprocessConfig | None = None,
        redactor: RedactorConfig | None = None,
        num_threads: int = 0,
    ) -> "EngineConfig":
        """Build an EngineConfig from exported ONNX artifacts inside ``models_dir``."""
        root = Path(models_dir)
        det_path = root / "detector.onnx"
        rec_quant = root / "recognizer_int8.onnx"
        rec_fp32 = root / "recognizer_fp32.onnx"
        rec_path = rec_quant if (quantized_recognizer and rec_quant.exists()) else rec_fp32

        vocab_path = root / "vocab.txt"
        vocab = vocab_path.read_text(encoding="utf-8") if vocab_path.exists() else DOCTR_DEFAULT_VOCAB

        return cls(
            detector=DetectorConfig(model_path=str(det_path), num_threads=num_threads),
            recognizer=RecognizerConfig(
                model_path=str(rec_path),
                vocab=vocab,
                num_threads=num_threads,
            ),
            preprocess=preprocess or PreprocessConfig(),
            redactor=redactor or RedactorConfig(),
        )
