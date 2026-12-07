"""End-to-end OCR + inpainting redaction pipeline orchestrator."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import EngineConfig, PreprocessConfig, RedactorConfig
from .detector import DetectionBox, TextDetector
from .preprocessing import Preprocessor, ensure_rgb_uint8
from .recognizer import TextRecognizer
from .redactor import InpaintRedactor


@dataclass(slots=True)
class DetectedWord:
    """Recognized word with its ``[top, left, bottom, right]`` pixel bounding box."""

    word: str
    bounding_box: list[int]
    confidence: float = 1.0

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize to the assignment's required JSON schema."""
        return {
            "word": self.word,
            "bounding_box": [int(v) for v in self.bounding_box],
        }


@dataclass(slots=True)
class OCRResult:
    """Complete result returned by ``OCREngine.process_image``."""

    words: list[DetectedWord]
    redacted_image: np.ndarray
    timings_ms: dict[str, float]

    def to_json_list(self) -> list[dict[str, Any]]:
        """Serialize detected words to the assignment JSON array."""
        return [w.to_output_dict() for w in self.words]


class OCREngine:
    """Modular CPU OCR & Redaction engine."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.preprocessor = Preprocessor(config.preprocess)
        self.detector = TextDetector(config.detector)
        self.recognizer = TextRecognizer(config.recognizer)
        self.redactor = InpaintRedactor(config.redactor)

    @classmethod
    def from_models_dir(cls,models_dir: str | Path = "models",*,quantized_recognizer: bool = True,
        preprocess: PreprocessConfig | None = None,) -> "OCREngine":
        """Convenience constructor loading exported ONNX artifacts from ``models_dir``."""
        cfg = EngineConfig.from_models_dir(
            models_dir,
            quantized_recognizer=quantized_recognizer,
            preprocess=preprocess,
        )
        return cls(cfg)

    def detect_and_recognize(self,rgb_image: np.ndarray,preprocess_cfg: PreprocessConfig | None = None,
    ) -> tuple[list[DetectedWord], np.ndarray, dict[str, float]]:
        """Preprocess image, detect word boxes, and transcribe each word crop."""
        t0 = time.perf_counter()
        raw_rgb = ensure_rgb_uint8(rgb_image)
        proc_rgb = self.preprocessor.apply(raw_rgb, preprocess_cfg)
        t1 = time.perf_counter()

        boxes = self.detector.detect(proc_rgb)
        t2 = time.perf_counter()

        crops = [proc_rgb[b.top : b.bottom, b.left : b.right] for b in boxes]
        preds = self.recognizer.recognize_crops(crops)
        t3 = time.perf_counter()

        scale = (preprocess_cfg or self.config.preprocess).scale
        orig_h, orig_w = raw_rgb.shape[:2]

        words: list[DetectedWord] = []
        for box, (text, conf) in zip(boxes, preds):
            if not text.strip():
                continue
            mapped_box = _rescale_box_to_original(box, scale, orig_h, orig_w)
            words.append(DetectedWord(word=text, bounding_box=mapped_box, confidence=round(conf, 4)))

        timings = {
            "preprocess_ms": round((t1 - t0) * 1000.0, 2),
            "detect_ms": round((t2 - t1) * 1000.0, 2),
            "recognize_ms": round((t3 - t2) * 1000.0, 2),
        }
        return words, raw_rgb, timings

    def redact(
        self,
        rgb_image: np.ndarray,
        words: list[DetectedWord],
        redactor_cfg: RedactorConfig | None = None,
    ) -> np.ndarray:
        """Apply inpainting redaction over all detected word bounding boxes."""
        boxes = [w.bounding_box for w in words]
        redactor = self.redactor if redactor_cfg is None else InpaintRedactor(redactor_cfg)
        return redactor.redact(rgb_image, boxes)

    def process_image(self,rgb_image: np.ndarray,preprocess_cfg: PreprocessConfig | None = None,
        redactor_cfg: RedactorConfig | None = None,) -> OCRResult:
        """Run full OCR detection, transcription, and inpainting redaction on an image."""
        t_start = time.perf_counter()
        words, raw_rgb, timings = self.detect_and_recognize(rgb_image, preprocess_cfg)

        t_red0 = time.perf_counter()
        redacted = self.redact(raw_rgb, words, redactor_cfg=redactor_cfg)
        t_red1 = time.perf_counter()

        timings["redact_ms"] = round((t_red1 - t_red0) * 1000.0, 2)
        timings["total_ms"] = round((t_red1 - t_start) * 1000.0, 2)
        return OCRResult(words=words, redacted_image=redacted, timings_ms=timings)

    def process_bytes(self,image_bytes: bytes,preprocess_cfg: PreprocessConfig | None = None,
        redactor_cfg: RedactorConfig | None = None,
    ) -> OCRResult:
        """Decode raw PNG/image bytes and run the full OCR + redaction pipeline."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image bytes.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.process_image(rgb, preprocess_cfg, redactor_cfg=redactor_cfg)

    def process_file(self,input_path: str | Path,output_dir: str | Path | None = None,
        preprocess_cfg: PreprocessConfig | None = None,
    ) -> tuple[Path, Path, OCRResult]:
        """Process an image file on disk and write ``<stem>_text.json`` and ``<stem>_redacted.png``."""
        in_path = Path(input_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input image not found: {in_path}")

        bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image file: {in_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        result = self.process_image(rgb, preprocess_cfg)

        out_root = Path(output_dir) if output_dir is not None else in_path.parent
        out_root.mkdir(parents=True, exist_ok=True)
        stem = in_path.stem

        json_path = out_root / f"{stem}_text.json"
        redacted_path = out_root / f"{stem}_redacted.png"

        json_path.write_text(json.dumps(result.to_json_list(), indent=2), encoding="utf-8")
        redacted_bgr = cv2.cvtColor(result.redacted_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(redacted_path), redacted_bgr)
        return json_path, redacted_path, result


def _rescale_box_to_original(box: DetectionBox, scale: float, orig_h: int, orig_w: int) -> list[int]:
    if scale == 1.0 or scale <= 0:
        return box.as_list()
    inv = 1.0 / scale
    top = int(np.clip(round(box.top * inv), 0, orig_h))
    left = int(np.clip(round(box.left * inv), 0, orig_w))
    bottom = int(np.clip(round(box.bottom * inv), 0, orig_h))
    right = int(np.clip(round(box.right * inv), 0, orig_w))
    return [top, left, bottom, right]
