"""Fine-tune DocTR CRNN MobileNetV3 on IIIT5K word recognition."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from doctr.models import crnn_mobilenet_v3_large
from torch.utils.data import DataLoader

from training.dataset import IIIT5KWordDataset, collate_word_batch
from training.metrics import compute_recognition_metrics


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_pytorch_model(model: torch.nn.Module,loader: DataLoader,device: torch.device,) -> dict[str, float]:
    """Run evaluation on a PyTorch CRNN model and return recognition metrics."""
    was_training = model.training
    model.eval()
    preds: list[str] = []
    targets: list[str] = []
    for images, labels in loader:
        images = images.to(device)
        out = model(images)
        preds.extend(word for word, _ in out["preds"])
        targets.extend(labels)

    if was_training:
        model.train()
    return compute_recognition_metrics(preds, targets, case_sensitive=False)


def train(args: argparse.Namespace) -> None:
    """Train/fine-tune CRNN on IIIT5K with train/val split and checkpointing."""
    set_seed(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Training on device: {device}")

    train_csv = Path(args.archive_dir) / "trainCharBound.csv"
    images_root = Path(args.archive_dir) / "IIIT5K-Word_V3.0" / "IIIT5K"
    df_train = pd.read_csv(train_csv, keep_default_na=False)

    all_indices = list(range(len(df_train)))
    rng = random.Random(args.seed)
    rng.shuffle(all_indices)
    val_count = max(1, int(round(len(all_indices) * args.val_split)))
    val_indices = all_indices[:val_count]
    tr_indices = all_indices[val_count:]

    train_ds = IIIT5KWordDataset(train_csv, images_root, indices=tr_indices, augment=True, label_col="chars")
    val_ds = IIIT5KWordDataset(train_csv, images_root, indices=val_indices, augment=False, label_col="chars")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_word_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_word_batch,
    )

    model = crnn_mobilenet_v3_large(pretrained=True).to(device)

    # Evaluate zero-shot pretrained baseline on validation split before fine-tuning
    baseline_val = evaluate_pytorch_model(model, val_loader, device)
    print(f"Pretrained Baseline Val Metrics: {baseline_val}", flush=True)

    param_groups = [
        {"params": model.feat_extractor.parameters(), "lr": args.lr * 0.25},
        {"params": model.decoder.parameters(), "lr": args.lr},
        {"params": model.linear.parameters(), "lr": args.lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_score = baseline_val["word_accuracy"]
    best_ckpt = models_dir / "recognizer_best.pt"
    torch.save({"state_dict": model.state_dict(), "vocab": model.vocab, "val_metrics": baseline_val}, best_ckpt)

    history: list[dict[str, object]] = [{"epoch": 0, "train_loss": None, "val_metrics": baseline_val}]

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0

        for images, labels in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(images, labels)
            loss = out["loss"]
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = round(running_loss / max(steps, 1), 4)
        val_metrics = evaluate_pytorch_model(model, val_loader, device)
        elapsed = round(time.perf_counter() - t0, 2)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['word_accuracy']:.4f} | val_ed={val_metrics['mean_edit_distance']:.4f} | "
            f"time={elapsed:.1f}s"
        )
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_metrics": val_metrics, "epoch_sec": elapsed})

        # Select best checkpoint prioritizing word accuracy, then lower edit distance
        score = val_metrics["word_accuracy"] - 0.001 * val_metrics["mean_edit_distance"]
        best_tie = best_score - 0.001 * history[0]["val_metrics"]["mean_edit_distance"]
        if val_metrics["word_accuracy"] > best_score or (
            val_metrics["word_accuracy"] == best_score and score >= best_tie
        ):
            best_score = val_metrics["word_accuracy"]
            torch.save({"state_dict": model.state_dict(), "vocab": model.vocab, "val_metrics": val_metrics}, best_ckpt)

    history_path = reports_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint to {best_ckpt} and history to {history_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune CRNN recognizer on IIIT5K")
    parser.add_argument("--archive-dir", default="archive", help="Path to IIIT5K archive directory")
    parser.add_argument("--models-dir", default="models", help="Directory to save trained checkpoints")
    parser.add_argument("--reports-dir", default="reports", help="Directory to save training reports")
    parser.add_argument("--epochs", type=int, default=6, help="Number of fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Initial AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation fraction of traindata.csv")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
