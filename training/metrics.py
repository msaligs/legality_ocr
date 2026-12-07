"""Evaluation metrics for word recognition, character alignment, and box detection."""

from __future__ import annotations

from typing import Sequence

from rapidfuzz.distance import Levenshtein


def compute_recognition_metrics(predictions: Sequence[str],targets: Sequence[str],*,case_sensitive: bool = False,
) -> dict[str, float]:
    """Compute Word Accuracy, Character Precision/Recall/F1, and Edit Distance metrics."""
    if len(predictions) != len(targets):
        raise ValueError(f"Mismatched lengths: {len(predictions)} predictions vs {len(targets)} targets")
    if not targets:
        return {
            "num_samples": 0,
            "word_accuracy": 0.0,
            "char_precision": 0.0,
            "char_recall": 0.0,
            "char_f1": 0.0,
            "mean_edit_distance": 0.0,
            "cer": 0.0,
            "normalized_edit_similarity": 0.0,
        }

    exact_matches = 0
    total_edit_dist = 0
    total_gt_chars = 0
    total_pred_chars = 0
    total_matched_chars = 0
    norm_sim_sum = 0.0

    for raw_pred, raw_gt in zip(predictions, targets):
        pred = raw_pred if case_sensitive else raw_pred.upper()
        gt = raw_gt if case_sensitive else raw_gt.upper()

        if pred == gt:
            exact_matches += 1

        dist = Levenshtein.distance(pred, gt)
        total_edit_dist += dist
        total_gt_chars += len(gt)
        total_pred_chars += len(pred)

        # Number of matched characters from optimal edit alignment (substitutions/indels excluded)
        opcodes = Levenshtein.opcodes(pred, gt)
        matched = sum((op.src_end - op.src_start) for op in opcodes if op.tag == "equal")
        total_matched_chars += matched

        denom = max(len(pred), len(gt), 1)
        norm_sim_sum += 1.0 - (dist / denom)

    n = len(targets)
    precision = total_matched_chars / max(total_pred_chars, 1)
    recall = total_matched_chars / max(total_gt_chars, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "num_samples": n,
        "word_accuracy": round(exact_matches / n, 4),
        "char_precision": round(precision, 4),
        "char_recall": round(recall, 4),
        "char_f1": round(f1, 4),
        "mean_edit_distance": round(total_edit_dist / n, 4),
        "cer": round(total_edit_dist / max(total_gt_chars, 1), 4),
        "normalized_edit_similarity": round(norm_sim_sum / n, 4),
    }


def compute_iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    """Compute IoU for two ``[top, left, bottom, right]`` boxes."""
    top = max(box_a[0], box_b[0])
    left = max(box_a[1], box_b[1])
    bottom = min(box_a[2], box_b[2])
    right = min(box_a[3], box_b[3])

    inter_h = max(0, bottom - top)
    inter_w = max(0, right - left)
    inter_area = inter_h * inter_w
    if inter_area == 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def match_page_predictions(
    pred_words: Sequence[tuple[str, list[int]]],
    gt_words: Sequence[tuple[str, list[int]]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Match predicted ``(word, box)`` pairs to ground truth via greedy max-IoU matching."""
    used_gt: set[int] = set()
    matched_pairs: list[tuple[str, str]] = []

    for p_word, p_box in pred_words:
        best_iou = 0.0
        best_idx = -1
        for idx, (_, g_box) in enumerate(gt_words):
            if idx in used_gt:
                continue
            iou = compute_iou(p_box, g_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            used_gt.add(best_idx)
            matched_pairs.append((p_word, gt_words[best_idx][0]))

    tp = len(matched_pairs)
    fp = len(pred_words) - tp
    fn = len(gt_words) - tp
    det_precision = tp / max(tp + fp, 1)
    det_recall = tp / max(tp + fn, 1)
    det_f1 = (2 * det_precision * det_recall / (det_precision + det_recall)) if (det_precision + det_recall) > 0 else 0.0

    e2e_exact = sum(1 for p, g in matched_pairs if p.upper() == g.upper())
    e2e_edit = sum(Levenshtein.distance(p.upper(), g.upper()) for p, g in matched_pairs)

    return {
        "det_tp": tp,
        "det_fp": fp,
        "det_fn": fn,
        "det_precision": round(det_precision, 4),
        "det_recall": round(det_recall, 4),
        "det_f1": round(det_f1, 4),
        "e2e_word_accuracy_on_matched": round(e2e_exact / max(tp, 1), 4),
        "e2e_word_accuracy_overall": round(e2e_exact / max(len(gt_words), 1), 4),
        "e2e_mean_edit_distance_on_matched": round(e2e_edit / max(tp, 1), 4),
    }
