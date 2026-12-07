"""FastAPI service exposing the CPU OCR & text redaction engine over HTTP."""

from __future__ import annotations

import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from ocr_engine import EngineConfig, OCREngine, OCRResult, PreprocessConfig, RedactorConfig


class WordItem(BaseModel):
    word: str
    bounding_box: list[int]


class OCRResponse(BaseModel):
    filename: str
    words: list[WordItem]
    timings_ms: dict[str, float]


class RedactOCRResponse(BaseModel):
    filename: str
    words: list[WordItem]
    redacted_image_base64: str
    timings_ms: dict[str, float]


def _resolve_models_dir() -> Path:
    env_dir = os.environ.get("OCR_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "models"


def create_app(models_dir: str | Path | None = None, quantized: bool = True) -> FastAPI:
    """Create a FastAPI app instance wired to the core OCREngine."""
    resolved_dir = Path(models_dir) if models_dir is not None else _resolve_models_dir()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        cfg = EngineConfig.from_models_dir(resolved_dir, quantized_recognizer=quantized)
        application.state.engine = OCREngine(cfg)
        yield

    application = FastAPI(
        title="OCR & Text Redaction Utility",
        description="CPU-optimized OCR transcription and inpainting-based text redaction service.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health() -> dict[str, object]:
        engine = getattr(application.state, "engine", None)
        return {"status": "ok", "models_loaded": engine is not None}

    async def _run_pipeline(file: UploadFile,scale: float,grayscale: bool,sharpen: bool,sharpen_strength: float,
        denoise: bool,clahe: bool,method: Literal["telea", "ns"] = "telea",) -> tuple[str, OCRResult]:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"Unsupported content type: {file.content_type}")

        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        engine: OCREngine = application.state.engine
        preprocess_cfg = PreprocessConfig(
            scale=scale,
            grayscale=grayscale,
            sharpen=sharpen,
            sharpen_strength=sharpen_strength,
            denoise=denoise,
            clahe=clahe,
        )
        redactor_cfg = RedactorConfig(
            method=method,
            inpaint_radius=engine.redactor.config.inpaint_radius,
            dilate_pixels=engine.redactor.config.dilate_pixels,
        )
        try:
            result = engine.process_bytes(payload, preprocess_cfg=preprocess_cfg, redactor_cfg=redactor_cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return file.filename or "image.png", result

    @application.post("/ocr", response_model=OCRResponse)
    async def ocr_only(
        file: UploadFile = File(...),
        scale: float = Query(1.0, gt=0.1, le=4.0),
        grayscale: bool = Query(False),
        sharpen: bool = Query(False),
        sharpen_strength: float = Query(1.0, ge=0.0, le=5.0),
        denoise: bool = Query(False),
        clahe: bool = Query(False),
    ) -> OCRResponse:
        filename, result = await _run_pipeline(file, scale, grayscale, sharpen, sharpen_strength, denoise, clahe)
        return OCRResponse(
            filename=filename,
            words=[WordItem(**w.to_output_dict()) for w in result.words],
            timings_ms=result.timings_ms,
        )

    @application.post("/redact")
    async def redact_only(
        file: UploadFile = File(...),
        scale: float = Query(1.0, gt=0.1, le=4.0),
        grayscale: bool = Query(False),
        sharpen: bool = Query(False),
        sharpen_strength: float = Query(1.0, ge=0.0, le=5.0),
        denoise: bool = Query(False),
        clahe: bool = Query(False),
        method: Literal["telea", "ns"] = Query("telea"),
    ) -> Response:
        filename, result = await _run_pipeline(
            file, scale, grayscale, sharpen, sharpen_strength, denoise, clahe, method=method
        )
        arr = cv2.cvtColor(result.redacted_image, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", arr)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode redacted PNG.")
        stem = Path(filename).stem
        return Response(
            content=encoded.tobytes(),
            media_type="image/png",
            headers={"Content-Disposition": f'inline; filename="{stem}_redacted.png"'},
        )

    @application.post("/redact-ocr", response_model=RedactOCRResponse)
    async def redact_and_ocr(
        file: UploadFile = File(...),
        scale: float = Query(1.0, gt=0.1, le=4.0),
        grayscale: bool = Query(False),
        sharpen: bool = Query(False),
        sharpen_strength: float = Query(1.0, ge=0.0, le=5.0),
        denoise: bool = Query(False),
        clahe: bool = Query(False),
        method: Literal["telea", "ns"] = Query("telea"),
    ) -> RedactOCRResponse:
        filename, result = await _run_pipeline(
            file, scale, grayscale, sharpen, sharpen_strength, denoise, clahe, method=method
        )
        redacted_bgr = cv2.cvtColor(result.redacted_image, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", redacted_bgr)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode redacted PNG.")
        b64_png = base64.b64encode(encoded.tobytes()).decode("ascii")
        return RedactOCRResponse(
            filename=filename,
            words=[WordItem(**w.to_output_dict()) for w in result.words],
            redacted_image_base64=b64_png,
            timings_ms=result.timings_ms,
        )

    return application


app = create_app()
