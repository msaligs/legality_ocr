"""Unit tests for ocr_engine preprocessing, CTC decoding, redaction, and metrics."""

from __future__ import annotations

import cv2
import numpy as np

from ocr_engine import (
    DetectionBox,
    InpaintRedactor,
    PreprocessConfig,
    Preprocessor,
    RedactorConfig,
    ctc_greedy_decode,
    resize_and_pad_rgb,
    sort_boxes_reading_order,
)
from training.metrics import compute_recognition_metrics, match_page_predictions


def test_extensible_preprocessor_steps() -> None:
    img = np.full((40, 80, 3), 120, dtype=np.uint8)
    img[10:20, 20:50] = [20, 180, 240]

    prep = Preprocessor()
    out = prep.apply(img, PreprocessConfig(scale=2.0, grayscale=True, sharpen=True))
    assert out.shape == (80, 160, 3)
    # Grayscale step makes R == G == B across channels
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])

    # Custom step registration
    prep.register_step("invert", lambda im, _cfg: 255 - im)
    out_custom = prep.apply(img, PreprocessConfig(steps=("invert",)))
    assert int(out_custom[0, 0, 0]) == 135


def test_resize_and_pad_aspect_ratio() -> None:
    crop = np.full((20, 40, 3), 255, dtype=np.uint8)
    padded, meta = resize_and_pad_rgb(crop, (32, 128), preserve_aspect_ratio=True, symmetric_pad=False)
    assert padded.shape == (32, 128, 3)
    assert meta["resized_h"] == 32
    assert meta["resized_w"] == 64
    assert meta["pad_left"] == 0
    # Right half is zero-padded
    assert padded[:, 70:].sum() == 0


def test_ctc_greedy_decode() -> None:
    vocab = "ABC"
    # Blank index is len(vocab) == 3
    logits = np.full((1, 6, 4), -10.0, dtype=np.float32)
    seq = [0, 0, 3, 1, 2, 2]  # A A <blank> B C C -> "ABC"
    for t, idx in enumerate(seq):
        logits[0, t, idx] = 10.0

    decoded = ctc_greedy_decode(logits, vocab)
    assert len(decoded) == 1
    assert decoded[0][0] == "ABC"
    assert decoded[0][1] > 0.99


def test_inpaint_redactor_removes_text_region() -> None:
    canvas = np.full((120, 240, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, "SECRET", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (10, 10, 10), 3)

    box = [40, 25, 85, 200]  # [top, left, bottom, right]
    redactor = InpaintRedactor(RedactorConfig(method="telea", inpaint_radius=3, dilate_pixels=3))
    redacted = redactor.redact(canvas, [box])

    assert redacted.shape == canvas.shape
    # Dark ink pixels inside the box should be filled with light background
    assert redacted[45:80, 30:190].min() > 180


def test_sort_boxes_reading_order() -> None:
    boxes = [
        DetectionBox(top=50, left=120, bottom=70, right=180, score=0.9),
        DetectionBox(top=10, left=100, bottom=30, right=160, score=0.9),
        DetectionBox(top=12, left=20, bottom=31, right=80, score=0.9),
        DetectionBox(top=48, left=20, bottom=69, right=90, score=0.9),
    ]
    ordered = sort_boxes_reading_order(boxes)
    assert [(b.top, b.left) for b in ordered] == [(12, 20), (10, 100), (48, 20), (50, 120)]


def test_recognition_and_detection_metrics() -> None:
    m = compute_recognition_metrics(["HELLO", "WRLD"], ["hello", "world"])
    assert m["word_accuracy"] == 0.5
    assert m["mean_edit_distance"] == 0.5
    assert 0.0 < m["char_precision"] <= 1.0
    assert 0.0 < m["char_recall"] < 1.0

    page_m = match_page_predictions(
        [("HELLO", [10, 10, 40, 90]), ("EXTRA", [100, 10, 130, 80])],
        [("HELLO", [12, 10, 42, 92]), ("WORLD", [10, 120, 40, 200])],
        iou_threshold=0.5,
    )
    assert page_m["det_tp"] == 1
    assert page_m["det_fp"] == 1
    assert page_m["det_fn"] == 1
    assert page_m["e2e_word_accuracy_on_matched"] == 1.0
