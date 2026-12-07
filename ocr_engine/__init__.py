"""Core OCR & Text Redaction Engine package."""

from .config import (
    DOCTR_DEFAULT_VOCAB,
    DetectorConfig,
    EngineConfig,
    PreprocessConfig,
    RecognizerConfig,
    RedactorConfig,
)
from .detector import DetectionBox, TextDetector, sort_boxes_reading_order
from .pipeline import DetectedWord, OCREngine, OCRResult
from .preprocessing import Preprocessor, ensure_rgb_uint8, normalize_to_nchw, resize_and_pad_rgb
from .recognizer import TextRecognizer, ctc_greedy_decode
from .redactor import InpaintRedactor

__all__ = [
    "DOCTR_DEFAULT_VOCAB",
    "DetectionBox",
    "DetectedWord",
    "DetectorConfig",
    "EngineConfig",
    "InpaintRedactor",
    "OCREngine",
    "OCRResult",
    "PreprocessConfig",
    "Preprocessor",
    "RecognizerConfig",
    "RedactorConfig",
    "TextDetector",
    "TextRecognizer",
    "ctc_greedy_decode",
    "ensure_rgb_uint8",
    "normalize_to_nchw",
    "resize_and_pad_rgb",
    "sort_boxes_reading_order",
]
