"""
Prepare a balanced CASIA v2.0 dataset (Authentic `Au/`, Tampered `Tp/`, Ground-Truth `Gt/`)
from HuggingFace `KhangTruong/Casia-v2.0` (authentic) and `KhangTruong/Casia-v2.0-Fake` (tampered + masks).

Usage:
    python -m detector.ml.prepare_casia --out-dir /path/to/casia2_data --max-per-class 800
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


def prepare_casia_from_hf(
    out_dir: str | Path,
    max_per_class: int = 800,
) -> dict[str, int]:
    from datasets import load_dataset

    root = Path(out_dir)
    au_dir = root / 'Au'
    tp_dir = root / 'Tp'
    gt_dir = root / 'Gt'
    for d in (au_dir, tp_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stream Authentic images from KhangTruong/Casia-v2.0
    print(f'Streaming up to {max_per_class} authentic images from KhangTruong/Casia-v2.0...')
    au_ds = load_dataset('KhangTruong/Casia-v2.0', split='cross_test', streaming=True)
    au_count = 0
    for idx, sample in enumerate(tqdm(au_ds, total=max_per_class, desc='Authentic (Au)')):
        if au_count >= max_per_class:
            break
        mask = sample['mask'].convert('L')
        if np.asarray(mask).max() > 0:
            continue
        img = sample['image'].convert('RGB')
        img.save(au_dir / f'Au_casia2_{idx:05d}.jpg', format='JPEG', quality=95)
        au_count += 1

    # 2. Stream Tampered images + Ground-Truth Masks from KhangTruong/Casia-v2.0-Fake
    print(f'Streaming up to {max_per_class} tampered images + masks from KhangTruong/Casia-v2.0-Fake...')
    tp_ds = load_dataset('KhangTruong/Casia-v2.0-Fake', split='train', streaming=True)
    tp_count = 0
    for idx, sample in enumerate(tqdm(tp_ds, total=max_per_class, desc='Tampered (Tp + Gt)')):
        if tp_count >= max_per_class:
            break
        img = sample['image'].convert('RGB')
        mask = sample['mask'].convert('L')
        stem = f'Tp_casia2_{idx:05d}'
        img.save(tp_dir / f'{stem}.jpg', format='JPEG', quality=95)
        mask.save(gt_dir / f'{stem}_gt.png', format='PNG')
        tp_count += 1

    counts = {'authentic': au_count, 'tampered': tp_count}
    print(f'Prepared CASIA v2.0 in {root}: {counts}')
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract balanced CASIA v2.0 Au/Tp/Gt folders.')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--max-per-class', type=int, default=800)
    args = parser.parse_args()
    prepare_casia_from_hf(out_dir=args.out_dir, max_per_class=args.max_per_class)
