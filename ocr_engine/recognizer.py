"""CPU ONNX Runtime text recognizer with pure-NumPy CTC greedy decoding."""

from __future__ import annotations

import re

import numpy as np

from .config import RecognizerConfig
from .detector import create_cpu_session
from .preprocessing import ensure_rgb_uint8, normalize_to_nchw, resize_and_pad_rgb


def ctc_greedy_decode(logits: np.ndarray, vocab: str) -> list[tuple[str, float]]:
    """Decode CTC logits ``(N, T, C)`` into ``(text, min_char_confidence)`` tuples."""
    if logits.size == 0:
        return []

    blank_idx = len(vocab)
    best_paths = np.argmax(logits, axis=-1)

    # Numerically stable softmax over vocab+blank dimension
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    max_probs = np.max(probs, axis=-1)

    results: list[tuple[str, float]] = []
    for path, path_probs in zip(best_paths, max_probs):
        run_starts = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
        labels = path[run_starts]
        label_probs = np.maximum.reduceat(path_probs, run_starts)

        keep = labels != blank_idx
        kept_labels = labels[keep]
        kept_probs = label_probs[keep]

        word = "".join(vocab[idx] for idx in kept_labels if 0 <= idx < len(vocab))
        conf = float(np.min(kept_probs)) if kept_probs.size > 0 else 0.0
        results.append((word, conf))

    return results


class TextRecognizer:
    """Batch-capable CPU ONNX Runtime CRNN word recognizer."""

    def __init__(self, config: RecognizerConfig) -> None:
        self.config = config
        self.session = create_cpu_session(config.model_path, config.num_threads)
        self.input_name = self.session.get_inputs()[0].name

    def recognize_crops(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Transcribe a list of cropped RGB word images on CPU."""
        if not crops:
            return []

        prepared = [
            resize_and_pad_rgb(
                ensure_rgb_uint8(crop),
                self.config.input_shape,
                preserve_aspect_ratio=True,
                symmetric_pad=False,
            )[0]
            for crop in crops
        ]

        decoded: list[tuple[str, float]] = []
        bs = max(1, self.config.batch_size)
        for start in range(0, len(prepared), bs):
            batch_imgs = prepared[start : start + bs]
            tensor = normalize_to_nchw(batch_imgs, self.config.mean, self.config.std)
            logits = self.session.run(None, {self.input_name: tensor})[0]
            decoded.extend(ctc_greedy_decode(logits, self.config.vocab))

        return [(self._format_text(text), conf) for text, conf in decoded]

    def _format_text(self, text: str) -> str:
        if self.config.alphanumeric_only:
            text = re.sub(r"[^A-Za-z0-9]", "", text)
        if self.config.uppercase_output:
            text = text.upper()
        return text
