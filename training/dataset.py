"""IIIT5K dataset loader and augmentation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from ocr_engine.config import DEFAULT_RECOGNIZER_MEAN, DEFAULT_RECOGNIZER_STD
from ocr_engine.preprocessing import ensure_rgb_uint8, resize_and_pad_rgb


class IIIT5KWordDataset(Dataset):
    """PyTorch Dataset for IIIT5K cropped word images (`traindata.csv` / `testdata.csv`)."""

    def __init__(
        self,
        csv_path: str | Path,
        images_root: str | Path,
        *,
        indices: list[int] | None = None,
        input_shape: tuple[int, int] = (32, 128),
        mean: tuple[float, float, float] = DEFAULT_RECOGNIZER_MEAN,
        std: tuple[float, float, float] = DEFAULT_RECOGNIZER_STD,
        augment: bool = False,
        label_col: str = "GroundTruth",
    ) -> None:
        df = pd.read_csv(csv_path, keep_default_na=False)
        if indices is not None:
            df = df.iloc[indices].reset_index(drop=True)

        self.images_root = Path(images_root)
        self.img_names: list[str] = df["ImgName"].astype(str).tolist()
        self.labels: list[str] = df[label_col].astype(str).tolist()
        self.input_shape = input_shape
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
        self.augment = augment

        self.aug_transform: Callable[[Image.Image], Image.Image] | None = None
        if augment:
            self.aug_transform = T.Compose(
                [
                    T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)], p=0.5),
                    T.RandomApply([T.RandomAffine(degrees=2, translate=(0.01, 0.02), scale=(0.95, 1.04))], p=0.35),
                    T.RandomGrayscale(p=0.1),
                ]
            )

    def __len__(self) -> int:
        return len(self.img_names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        img_path = self.images_root / self.img_names[idx]
        with Image.open(img_path) as pil_img:
            pil_rgb = pil_img.convert("RGB")
            if self.aug_transform is not None:
                pil_rgb = self.aug_transform(pil_rgb)
            rgb = ensure_rgb_uint8(np.asarray(pil_rgb))

        padded, _ = resize_and_pad_rgb(
            rgb,
            self.input_shape,
            preserve_aspect_ratio=True,
            symmetric_pad=False,
        )
        chw = np.transpose(padded.astype(np.float32) / 255.0, (2, 0, 1))
        chw = (chw - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(chw)), self.labels[idx]


def collate_word_batch(batch: list[tuple[torch.Tensor, str]]) -> tuple[torch.Tensor, list[str]]:
    """Collate `(tensor, word_label)` items into a batch."""
    images, labels = zip(*batch)
    return torch.stack(list(images), dim=0), list(labels)


def load_raw_crop(images_root: str | Path, img_name: str) -> np.ndarray:
    """Load a raw RGB uint8 crop from disk."""
    bgr = cv2.imread(str(Path(images_root) / img_name), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {Path(images_root) / img_name}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
