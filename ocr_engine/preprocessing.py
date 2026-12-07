"""Extensible image preprocessing and aspect-ratio-preserving tensor preparation."""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from .config import PreprocessConfig

PreprocessStepFn = Callable[[np.ndarray, PreprocessConfig], np.ndarray]

DEFAULT_STEP_ORDER: tuple[str, ...] = ("scale", "denoise", "grayscale", "clahe", "sharpen")


def _step_scale(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if cfg.scale == 1.0 or cfg.scale <= 0:
        return image
    h, w = image.shape[:2]
    new_w = max(1, int(round(w * cfg.scale)))
    new_h = max(1, int(round(h * cfg.scale)))
    interp = cv2.INTER_CUBIC if cfg.scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def _step_denoise(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if not cfg.denoise:
        return image
    return cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)


def _step_grayscale(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if not cfg.grayscale:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _step_clahe(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if not cfg.clahe:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2RGB)


def _step_sharpen(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if not cfg.sharpen:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.2)
    alpha = 1.0 + max(0.0, cfg.sharpen_strength)
    beta = -max(0.0, cfg.sharpen_strength)
    return cv2.addWeighted(image, alpha, blurred, beta, 0)


class Preprocessor:
    """Composable image preprocessing pipeline with runtime step registration."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()
        self._registry: dict[str, PreprocessStepFn] = {
            "scale": _step_scale,
            "denoise": _step_denoise,
            "grayscale": _step_grayscale,
            "clahe": _step_clahe,
            "sharpen": _step_sharpen,
        }

    def register_step(self, name: str, fn: PreprocessStepFn) -> None:
        """Register a custom preprocessing step function ``(rgb_image, config) -> rgb_image``."""
        self._registry[name] = fn

    def available_steps(self) -> list[str]:
        """Return registered preprocessing step names."""
        return list(self._registry.keys())

    def apply(self, rgb_image: np.ndarray, config: PreprocessConfig | None = None) -> np.ndarray:
        """Apply enabled preprocessing steps to an RGB uint8 image."""
        cfg = config or self.config
        img = ensure_rgb_uint8(rgb_image)
        steps = cfg.steps if cfg.steps is not None else DEFAULT_STEP_ORDER
        for step_name in steps:
            if step_name not in self._registry:
                raise KeyError(f"Unknown preprocessing step '{step_name}'. Registered: {self.available_steps()}")
            img = self._registry[step_name](img, cfg)
        return img


def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize arbitrary grayscale/RGBA/BGR-free ndarray into contiguous RGB uint8."""
    if image.ndim == 2:
        img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        img = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        img = image
    else:
        raise ValueError(f"Expected 2D or 3/4-channel image, got shape {image.shape}")

    if img.dtype != np.uint8:
        scale = 255.0 if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0 else 1.0
        img = np.clip(img * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def resize_and_pad_rgb(
    rgb_image: np.ndarray,
    target_size: tuple[int, int],
    *,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    """Resize an RGB image to ``target_size`` (H, W) with optional aspect ratio preservation & padding.

    Returns:
        Tuple of ``(padded_rgb, meta)`` where ``meta`` holds padding/resized dimensions
        for mapping normalized coordinates back to the source image.
    """
    target_h, target_w = target_size
    src_h, src_w = rgb_image.shape[:2]

    if not preserve_aspect_ratio or (src_h / max(src_w, 1)) == (target_h / max(target_w, 1)):
        resized = cv2.resize(rgb_image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return resized, {
            "pad_left": 0,
            "pad_top": 0,
            "resized_w": target_w,
            "resized_h": target_h,
            "target_w": target_w,
            "target_h": target_h,
        }

    actual_ratio = src_h / max(src_w, 1)
    target_ratio = target_h / max(target_w, 1)

    if actual_ratio > target_ratio:
        resized_h = target_h
        resized_w = max(int(target_h / actual_ratio), 1)
    else:
        resized_w = target_w
        resized_h = max(int(target_w * actual_ratio), 1)

    interp = cv2.INTER_AREA if (resized_h < src_h or resized_w < src_w) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_image, (resized_w, resized_h), interpolation=interp)

    pad_w = target_w - resized_w
    pad_h = target_h - resized_h
    if symmetric_pad:
        pad_left = math.ceil(pad_w / 2)
        pad_top = math.ceil(pad_h / 2)
    else:
        pad_left = 0
        pad_top = 0

    pad_right = pad_w - pad_left
    pad_bottom = pad_h - pad_top
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    return padded, {
        "pad_left": pad_left,
        "pad_top": pad_top,
        "resized_w": resized_w,
        "resized_h": resized_h,
        "target_w": target_w,
        "target_h": target_h,
    }


def normalize_to_nchw(
    rgb_images: list[np.ndarray],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> np.ndarray:
    """Convert a list of same-sized RGB uint8 images into normalized float32 NCHW batch."""
    arr = np.stack(rgb_images, axis=0).astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    return np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
