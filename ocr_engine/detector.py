"""CPU ONNX Runtime text detector using DBNet probability maps."""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper

from .config import DetectorConfig
from .preprocessing import normalize_to_nchw, resize_and_pad_rgb


@dataclass(slots=True)
class DetectionBox:
    """Single detected word region in pixel coordinates ``[top, left, bottom, right]``."""

    top: int
    left: int
    bottom: int
    right: int
    score: float

    def as_list(self) -> list[int]:
        """Return ``[top, left, bottom, right]`` integer coordinates."""
        return [self.top, self.left, self.bottom, self.right]


def create_cpu_session(model_path: str, num_threads: int = 0) -> ort.InferenceSession:
    """Create an optimized ONNX Runtime CPU inference session."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    threads = num_threads if num_threads > 0 else min(os.cpu_count() or 4, 8)
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


class TextDetector:
    """Detects word-level bounding boxes in RGB images on CPU via ONNX Runtime."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.session = create_cpu_session(config.model_path, config.num_threads)
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, rgb_image: np.ndarray) -> list[DetectionBox]:
        """Detect word bounding boxes sorted in reading order."""
        orig_h, orig_w = rgb_image.shape[:2]
        padded, meta = resize_and_pad_rgb(
            rgb_image,
            self.config.input_size,
            preserve_aspect_ratio=True,
            symmetric_pad=True,
        )
        tensor = normalize_to_nchw([padded], self.config.mean, self.config.std)
        logits = self.session.run(None, {self.input_name: tensor})[0]
        # Stable sigmoid on raw DBNet logits -> (H, W)
        logits_2d = np.clip(logits[0, 0], -60.0, 60.0)
        prob_map = 1.0 / (1.0 + np.exp(-logits_2d))

        raw_boxes = self._bitmap_to_boxes(prob_map)
        boxes = self._unpad_and_scale_boxes(raw_boxes, meta, orig_h, orig_w)
        return sort_boxes_reading_order(boxes)

    def _bitmap_to_boxes(self, prob_map: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        bitmap = (prob_map > self.config.bin_thresh).astype(np.uint8)
        map_h, map_w = bitmap.shape[:2]
        contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[float, float, float, float, float]] = []

        for contour in contours:
            pts = contour[:, 0]
            if np.any(pts.max(axis=0) - pts.min(axis=0) < self.config.min_box_size):
                continue

            x, y, w, h = cv2.boundingRect(contour)
            rect_poly = np.array([[x, y], [x, y + h], [x + w, y + h], [x + w, y]], dtype=np.int32)
            score = self._box_score(prob_map, rect_poly)
            if score < self.config.box_thresh:
                continue

            expanded = self._unclip_rect(rect_poly)
            if expanded is None:
                continue
            ex, ey, ew, eh = expanded
            if ew < self.config.min_box_size or eh < self.config.min_box_size:
                continue

            boxes.append((ex / map_w, ey / map_h, (ex + ew) / map_w, (ey + eh) / map_h, score))

        return boxes

    @staticmethod
    def _box_score(prob_map: np.ndarray, poly: np.ndarray) -> float:
        map_h, map_w = prob_map.shape[:2]
        xmin = max(0, int(np.floor(poly[:, 0].min())))
        xmax = min(map_w - 1, int(np.ceil(poly[:, 0].max())))
        ymin = max(0, int(np.floor(poly[:, 1].min())))
        ymax = min(map_h - 1, int(np.ceil(poly[:, 1].max())))
        if xmax < xmin or ymax < ymin:
            return 0.0

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        shifted = poly.copy()
        shifted[:, 0] -= xmin
        shifted[:, 1] -= ymin
        cv2.fillPoly(mask, [shifted], 1)
        return float(cv2.mean(prob_map[ymin : ymax + 1, xmin : xmax + 1], mask)[0])

    def _unclip_rect(self, poly: np.ndarray) -> tuple[int, int, int, int] | None:
        area = cv2.contourArea(poly)
        length = cv2.arcLength(poly, closed=True)
        if length <= 0:
            return None
        distance = area * self.config.unclip_ratio / length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(poly.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        if not expanded:
            return None
        largest = max(expanded, key=len)
        return cv2.boundingRect(np.asarray(largest, dtype=np.int32))

    @staticmethod
    def _unpad_and_scale_boxes(
        norm_boxes: list[tuple[float, float, float, float, float]],
        meta: dict[str, int],
        orig_h: int,
        orig_w: int,
    ) -> list[DetectionBox]:
        target_w = meta["target_w"]
        target_h = meta["target_h"]
        pad_left = meta["pad_left"]
        pad_top = meta["pad_top"]
        resized_w = max(meta["resized_w"], 1)
        resized_h = max(meta["resized_h"], 1)

        out: list[DetectionBox] = []
        for xmin_n, ymin_n, xmax_n, ymax_n, score in norm_boxes:
            x1 = (xmin_n * target_w - pad_left) * (orig_w / resized_w)
            x2 = (xmax_n * target_w - pad_left) * (orig_w / resized_w)
            y1 = (ymin_n * target_h - pad_top) * (orig_h / resized_h)
            y2 = (ymax_n * target_h - pad_top) * (orig_h / resized_h)

            left = int(np.clip(round(x1), 0, orig_w))
            right = int(np.clip(round(x2), 0, orig_w))
            top = int(np.clip(round(y1), 0, orig_h))
            bottom = int(np.clip(round(y2), 0, orig_h))
            if right - left >= 2 and bottom - top >= 2:
                out.append(DetectionBox(top=top, left=left, bottom=bottom, right=right, score=score))
        return out


def sort_boxes_reading_order(boxes: list[DetectionBox]) -> list[DetectionBox]:
    """Sort word boxes top-to-bottom into lines, then left-to-right within each line."""
    if not boxes:
        return []
    heights = [b.bottom - b.top for b in boxes]
    line_tol = max(6.0, float(np.median(heights)) * 0.5)
    sorted_by_y = sorted(boxes, key=lambda b: (b.top + b.bottom) * 0.5)

    lines: list[list[DetectionBox]] = []
    for box in sorted_by_y:
        cy = (box.top + box.bottom) * 0.5
        if not lines:
            lines.append([box])
            continue
        prev_cy = float(np.mean([(b.top + b.bottom) * 0.5 for b in lines[-1]]))
        if abs(cy - prev_cy) <= line_tol:
            lines[-1].append(box)
        else:
            lines.append([box])

    ordered: list[DetectionBox] = []
    for line in lines:
        ordered.extend(sorted(line, key=lambda b: b.left))
    return ordered
