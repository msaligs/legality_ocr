"""Comprehensive evaluation on IIIT5K test set and synthetic multi-word document pages."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from doctr.models import crnn_mobilenet_v3_large
from torch.utils.data import DataLoader

from ocr_engine import EngineConfig, OCREngine, RecognizerConfig, TextRecognizer
from training.dataset import IIIT5KWordDataset, collate_word_batch, load_raw_crop
from training.metrics import compute_recognition_metrics, match_page_predictions


def evaluate_onnx_recognizer(
    onnx_path: Path,
    vocab: str,
    crops: list[np.ndarray],
    targets: list[str],
) -> dict[str, float]:
    """Evaluate an exported ONNX recognizer on cropped IIIT5K word images."""
    rec = TextRecognizer(RecognizerConfig(model_path=str(onnx_path), vocab=vocab, batch_size=64))
    preds = [text for text, _ in rec.recognize_crops(crops)]
    return compute_recognition_metrics(preds, targets, case_sensitive=False)


def evaluate_synthetic_pages(
    engine: OCREngine,
    test_df: pd.DataFrame,
    images_root: Path,
    *,
    num_pages: int = 25,
    seed: int = 42,
) -> dict[str, object]:
    """Build synthetic multi-word pages from IIIT5K test crops to evaluate detection, e2e OCR, and redaction."""
    rng = random.Random(seed)
    indices = list(range(len(test_df)))

    total_tp = total_fp = total_fn = 0
    matched_e2e_accs: list[float] = []
    overall_e2e_accs: list[float] = []
    matched_eds: list[float] = []
    redacted_residual_words = 0

    for page_idx in range(num_pages):
        canvas_h, canvas_w = 720, 1024
        bg_val = rng.randint(230, 250)
        canvas = np.full((canvas_h, canvas_w, 3), bg_val, dtype=np.uint8)

        chosen = rng.sample(indices, k=10)
        gt_items: list[tuple[str, list[int]]] = []

        cursor_y = 40
        cursor_x = 40
        row_max_h = 0

        for idx in chosen:
            row = test_df.iloc[idx]
            crop = load_raw_crop(images_root, row["ImgName"])
            ch, cw = crop.shape[:2]
            # Normalize crop height to realistic readable document word size (28-44 px)
            target_h = rng.randint(28, 44)
            scale = target_h / max(ch, 1)
            new_w = max(8, min(int(round(cw * scale)), 320))
            resized = cv2.resize(crop, (new_w, target_h), interpolation=cv2.INTER_LINEAR)

            if cursor_x + new_w + 40 > canvas_w:
                cursor_x = 40
                cursor_y += row_max_h + rng.randint(28, 48)
                row_max_h = 0
            if cursor_y + target_h + 40 > canvas_h:
                break

            canvas[cursor_y : cursor_y + target_h, cursor_x : cursor_x + new_w] = resized
            gt_items.append((str(row["GroundTruth"]), [cursor_y, cursor_x, cursor_y + target_h, cursor_x + new_w]))
            cursor_x += new_w + rng.randint(28, 60)
            row_max_h = max(row_max_h, target_h)

        result = engine.process_image(canvas)
        pred_items = [(w.word, w.bounding_box) for w in result.words]
        page_metrics = match_page_predictions(pred_items, gt_items, iou_threshold=0.5)

        total_tp += int(page_metrics["det_tp"])
        total_fp += int(page_metrics["det_fp"])
        total_fn += int(page_metrics["det_fn"])
        matched_e2e_accs.append(float(page_metrics["e2e_word_accuracy_on_matched"]))
        overall_e2e_accs.append(float(page_metrics["e2e_word_accuracy_overall"]))
        matched_eds.append(float(page_metrics["e2e_mean_edit_distance_on_matched"]))

        # Verify redaction leaves 0 (or minimal) detectable words when re-running OCR
        recheck = engine.process_image(result.redacted_image)
        redacted_residual_words += len(recheck.words)

    det_p = total_tp / max(total_tp + total_fp, 1)
    det_r = total_tp / max(total_tp + total_fn, 1)
    det_f1 = (2 * det_p * det_r / (det_p + det_r)) if (det_p + det_r) > 0 else 0.0

    return {
        "num_synthetic_pages": num_pages,
        "det_precision": round(det_p, 4),
        "det_recall": round(det_r, 4),
        "det_f1": round(det_f1, 4),
        "e2e_word_accuracy_on_matched": round(float(np.mean(matched_e2e_accs)), 4),
        "e2e_word_accuracy_overall": round(float(np.mean(overall_e2e_accs)), 4),
        "e2e_mean_edit_distance_on_matched": round(float(np.mean(matched_eds)), 4),
        "redacted_residual_words_total": redacted_residual_words,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR models on IIIT5K test set and synthetic pages")
    parser.add_argument("--archive-dir", default="archive")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--synthetic-pages", type=int, default=25)
    args = parser.parse_args()

    archive_dir = Path(args.archive_dir)
    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    test_csv = archive_dir / "testdata.csv"
    images_root = archive_dir / "IIIT5K-Word_V3.0" / "IIIT5K"
    test_df = pd.read_csv(test_csv, keep_default_na=False)
    targets = test_df["GroundTruth"].astype(str).tolist()

    # 1. Evaluate PyTorch models (Pretrained Baseline vs Fine-Tuned)
    test_ds = IIIT5KWordDataset(test_csv, images_root, augment=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_word_batch)

    baseline_pt = crnn_mobilenet_v3_large(pretrained=True).eval()
    base_preds: list[str] = []
    with torch.no_grad():
        for images, _ in test_loader:
            base_preds.extend(w for w, _ in baseline_pt(images)["preds"])
    baseline_metrics = compute_recognition_metrics(base_preds, targets, case_sensitive=False)

    ckpt_path = models_dir / "recognizer_best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    finetuned_pt = crnn_mobilenet_v3_large(pretrained=True).eval()
    finetuned_pt.load_state_dict(ckpt["state_dict"])
    ft_preds: list[str] = []
    with torch.no_grad():
        for images, _ in test_loader:
            ft_preds.extend(w for w, _ in finetuned_pt(images)["preds"])
    finetuned_metrics = compute_recognition_metrics(ft_preds, targets, case_sensitive=False)

    # 2. Evaluate ONNX FP32 and ONNX INT8 recognizers via core engine
    vocab = (models_dir / "vocab.txt").read_text(encoding="utf-8")
    raw_crops = [load_raw_crop(images_root, name) for name in test_df["ImgName"].astype(str)]
    onnx_fp32_metrics = evaluate_onnx_recognizer(models_dir / "recognizer_fp32.onnx", vocab, raw_crops, targets)
    onnx_int8_metrics = evaluate_onnx_recognizer(models_dir / "recognizer_int8.onnx", vocab, raw_crops, targets)

    # 3. Evaluate end-to-end detector + recognizer + redactor on synthetic pages
    engine = OCREngine(EngineConfig.from_models_dir(models_dir, quantized_recognizer=True))
    e2e_metrics = evaluate_synthetic_pages(engine, test_df, images_root, num_pages=args.synthetic_pages)

    results = {
        "iiit5k_test_recognition": {
            "pretrained_baseline_pytorch": baseline_metrics,
            "finetuned_pytorch_fp32": finetuned_metrics,
            "finetuned_onnx_fp32": onnx_fp32_metrics,
            "finetuned_onnx_int8": onnx_int8_metrics,
        },
        "synthetic_multiword_e2e_and_redaction": e2e_metrics,
    }
    out_path = reports_dir / "evaluation_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
