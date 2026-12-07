"""Inpainting-based text redaction module."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .config import RedactorConfig
from .detector import DetectionBox
from .preprocessing import ensure_rgb_uint8


class InpaintRedactor:
    """Removes detected text regions from images using mask dilation + OpenCV inpainting."""

    def __init__(self, config: RedactorConfig | None = None) -> None:
        self.config = config or RedactorConfig()

    def create_mask(self, image_shape: tuple[int, ...], boxes: Sequence[DetectionBox | Sequence[int]]) -> np.ndarray:
        """Create a binary uint8 mask covering all bounding boxes ``[top, left, bottom, right]``."""
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for box in boxes:
            if isinstance(box, DetectionBox):
                top, left, bottom, right = box.top, box.left, box.bottom, box.right
            else:
                top, left, bottom, right = (int(v) for v in box)
            top = max(0, min(top, h))
            bottom = max(0, min(bottom, h))
            left = max(0, min(left, w))
            right = max(0, min(right, w))
            if bottom > top and right > left:
                mask[top:bottom, left:right] = 255

        if self.config.dilate_pixels > 0 and np.any(mask):
            k = 2 * self.config.dilate_pixels + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.dilate(mask, kernel, iterations=1)
        return mask

    def redact(self, rgb_image: np.ndarray, boxes: Sequence[DetectionBox | Sequence[int]]) -> np.ndarray:
        """Inpaint all detected text boxes so no visible text remains."""
        img = ensure_rgb_uint8(rgb_image)
        if not boxes:
            return img.copy()

        mask = self.create_mask(img.shape, boxes)
        if not np.any(mask):
            return img.copy()

        flags = cv2.INPAINT_TELEA if self.config.method == "telea" else cv2.INPAINT_NS
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr, mask, self.config.inpaint_radius, flags)
        return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
