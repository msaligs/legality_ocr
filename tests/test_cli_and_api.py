"""End-to-end integration tests for exported ONNX OCREngine, CLI, and FastAPI app."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from cli.main import main as cli_main
from ocr_engine import EngineConfig, OCREngine, PreprocessConfig

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _make_sample_document(path: Path | None = None) -> np.ndarray:
    img = np.full((240, 520, 3), 245, dtype=np.uint8)
    cv2.putText(img, "INVOICE", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 3)
    cv2.putText(img, "TOTAL 2026", (40, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3)
    if path is not None:
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return img


@pytest.mark.skipif(not (MODELS_DIR / "recognizer_int8.onnx").exists(), reason="Exported ONNX models not present yet")
def test_engine_end_to_end_ocr_and_redaction() -> None:
    engine = OCREngine(EngineConfig.from_models_dir(MODELS_DIR, quantized_recognizer=True))
    doc = _make_sample_document()
    res = engine.process_image(doc, preprocess_cfg=PreprocessConfig(sharpen=True))

    words = [w.word for w in res.words]
    assert any("INVOICE" in w for w in words)
    assert any("2026" in w or "TOTAL" in w for w in words)
    for w in res.words:
        top, left, bottom, right = w.bounding_box
        assert 0 <= top < bottom <= doc.shape[0]
        assert 0 <= left < right <= doc.shape[1]

    # Re-running OCR on redacted image should detect no residual words
    recheck = engine.process_image(res.redacted_image)
    assert len(recheck.words) == 0


@pytest.mark.skipif(not (MODELS_DIR / "recognizer_int8.onnx").exists(), reason="Exported ONNX models not present yet")
def test_cli_produces_json_and_redacted_png(tmp_path: Path) -> None:
    img_path = tmp_path / "sample_doc.png"
    _make_sample_document(img_path)

    exit_code = cli_main([str(img_path), "--models-dir", str(MODELS_DIR)])
    assert exit_code == 0

    json_out = tmp_path / "sample_doc_text.json"
    png_out = tmp_path / "sample_doc_redacted.png"
    assert json_out.is_file()
    assert png_out.is_file()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) >= 2
    assert set(data[0].keys()) == {"word", "bounding_box"}
    assert len(data[0]["bounding_box"]) == 4


@pytest.mark.skipif(not (MODELS_DIR / "recognizer_int8.onnx").exists(), reason="Exported ONNX models not present yet")
def test_fastapi_endpoints(tmp_path: Path) -> None:
    img_path = tmp_path / "api_doc.png"
    _make_sample_document(img_path)
    img_bytes = img_path.read_bytes()

    app = create_app(models_dir=MODELS_DIR, quantized=True)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["models_loaded"] is True

        r_ocr = client.post("/ocr", files={"file": ("api_doc.png", img_bytes, "image/png")})
        assert r_ocr.status_code == 200
        body_ocr = r_ocr.json()
        assert len(body_ocr["words"]) >= 2

        r_redact = client.post("/redact", files={"file": ("api_doc.png", img_bytes, "image/png")})
        assert r_redact.status_code == 200
        assert r_redact.headers["content-type"] == "image/png"
        assert len(r_redact.content) > 100

        r_both = client.post(
            "/redact-ocr?grayscale=true&sharpen=true",
            files={"file": ("api_doc.png", img_bytes, "image/png")},
        )
        assert r_both.status_code == 200
        body_both = r_both.json()
        assert len(body_both["words"]) >= 2
        decoded = base64.b64decode(body_both["redacted_image_base64"])
        assert decoded[:8] == b"\x89PNG\r\n\x1a\n"
