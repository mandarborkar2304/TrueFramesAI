"""
PyTorch Dataset & Augmentation Pipeline for CASIA / Forgery Detection Datasets.
Generates paired (rgb, ela, label, optional_mask) samples with JPEG compression robustness.
"""

import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .forensics import normalize_rgb_image

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def _compute_ela_map(rgb_image: Image.Image, quality: int = 90, scale: float = 12.0) -> np.ndarray:
    buf = io.BytesIO()
    rgb_image.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        resaved_arr = np.asarray(resaved.convert('RGB'), dtype=np.int16)
    orig_arr = np.asarray(rgb_image, dtype=np.int16)
    diff = np.abs(orig_arr - resaved_arr).astype(np.float32) * (scale / 255.0)
    return np.clip(diff, 0.0, 1.0)


class CASIAForensicsDataset(Dataset):
    """Dataset yielding (rgb_tensor, ela_tensor, label, mask_tensor) tuples."""

    def __init__(
        self,
        samples: list[tuple[Path, int, Path | None]],
        image_size: tuple[int, int] = (224, 224),
        augment: bool = False,
        jpeg_aug_prob: float = 0.35,
    ):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        self.jpeg_aug_prob = jpeg_aug_prob

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, mask_path = self.samples[idx]
        with Image.open(img_path) as raw:
            rgb = normalize_rgb_image(raw).resize(self.image_size, Image.Resampling.BILINEAR)

        mask_img = None
        if mask_path is not None and mask_path.exists():
            with Image.open(mask_path) as m_raw:
                mask_img = m_raw.convert('L').resize(self.image_size, Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if mask_img is not None:
                    mask_img = mask_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < self.jpeg_aug_prob:
                q = random.randint(70, 95)
                buf = io.BytesIO()
                rgb.save(buf, format='JPEG', quality=q)
                buf.seek(0)
                rgb = Image.open(buf).convert('RGB')

        ela_np = _compute_ela_map(rgb, quality=90, scale=12.0)
        rgb_np = np.asarray(rgb, dtype=np.float32) / 255.0

        rgb_tensor = torch.from_numpy(rgb_np.transpose(2, 0, 1)).contiguous()
        ela_tensor = torch.from_numpy(ela_np.transpose(2, 0, 1)).contiguous()
        label_tensor = torch.tensor(float(label), dtype=torch.float32)

        if mask_img is not None:
            mask_np = (np.asarray(mask_img, dtype=np.float32) > 127.0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
        else:
            mask_tensor = torch.zeros((1, *self.image_size), dtype=torch.float32)

        has_mask = torch.tensor(mask_img is not None, dtype=torch.bool)
        return rgb_tensor, ela_tensor, label_tensor, mask_tensor, has_mask


def build_dataloaders(
    authentic_dir: str | Path,
    tampered_dir: str | Path,
    masks_dir: str | Path | None = None,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 0,
    max_per_class: int | None = None,
) -> tuple[DataLoader, DataLoader, list[int]]:
    """Create stratified train/val DataLoaders with class-balanced sampling."""
    from sklearn.model_selection import train_test_split

    auth_files = sorted(
        p for p in Path(authentic_dir).iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS
    )
    tamp_files = sorted(
        p for p in Path(tampered_dir).iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS
    )

    if max_per_class is not None:
        auth_files = auth_files[:max_per_class]
        tamp_files = tamp_files[:max_per_class]

    if not auth_files or not tamp_files:
        raise ValueError('Both authentic_dir and tampered_dir must contain at least one image.')

    mask_root = Path(masks_dir) if masks_dir else None
    samples: list[tuple[Path, int, Path | None]] = []
    labels: list[int] = []

    for p in auth_files:
        samples.append((p, 0, None))
        labels.append(0)

    for p in tamp_files:
        mask_match = None
        if mask_root is not None and mask_root.exists():
            candidate = mask_root / f'{p.stem}_gt.png'
            if candidate.exists():
                mask_match = candidate
        samples.append((p, 1, mask_match))
        labels.append(1)

    train_samples, val_samples, train_labels, val_labels = train_test_split(
        samples,
        labels,
        test_size=val_split,
        random_state=42,
        stratify=labels,
    )

    class_counts = np.bincount(train_labels)
    sample_weights = [1.0 / max(1, int(class_counts[y])) for y in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_ds = CASIAForensicsDataset(train_samples, image_size=image_size, augment=True)
    val_ds = CASIAForensicsDataset(val_samples, image_size=image_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, val_labels
