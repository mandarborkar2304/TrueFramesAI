"""
Two-Phase Dual-Stream Training Pipeline for TrueFrame AI.

Usage (from backend/):
    python -m detector.ml.train --authentic-dir path/to/CASIA/Au --tampered-dir path/to/CASIA/Tp
"""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from detector.ml.architecture import (  # noqa: E402
    BackboneName,
    build_dual_stream_model,
    unfreeze_backbone_for_finetuning,
)
from detector.ml.detector import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH  # noqa: E402

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def _compute_ela_tensor_from_path(path_bytes: bytes, target_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Load RGB and compute scaled JPEG Q90 ELA map synchronously inside tf.py_function."""
    path = Path(path_bytes.decode('utf-8'))
    with Image.open(path) as img:
        rgb = img.convert('RGB').resize(target_size, Image.Resampling.BILINEAR)
    rgb_arr = np.asarray(rgb, dtype=np.int16)

    buf = io.BytesIO()
    rgb.save(buf, format='JPEG', quality=90)
    buf.seek(0)
    with Image.open(buf) as resaved:
        resaved_arr = np.asarray(resaved.convert('RGB'), dtype=np.int16)

    diff = np.abs(rgb_arr - resaved_arr).astype(np.float32) * (12.0 / 255.0)
    rgb_norm = (rgb_arr.astype(np.float32)) / 255.0
    ela_norm = np.clip(diff, 0.0, 1.0)
    return rgb_norm, ela_norm


def build_dual_stream_datasets(
    authentic_dir: str | Path,
    tampered_dir: str | Path,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
):
    """Stream (rgb, ela) image pairs from disk without materializing the full dataset in RAM."""
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight

    auth_paths = [str(p) for p in Path(authentic_dir).iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
    tamp_paths = [str(p) for p in Path(tampered_dir).iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]

    if not auth_paths or not tamp_paths:
        raise ValueError('Both authentic_dir and tampered_dir must contain supported image files.')

    all_paths = auth_paths + tamp_paths
    all_labels = [0] * len(auth_paths) + [1] * len(tamp_paths)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=validation_split,
        random_state=42,
        stratify=all_labels,
    )

    weights_arr = compute_class_weight(
        class_weight='balanced',
        classes=np.array([0, 1]),
        y=np.array(train_labels),
    )
    class_weights = {0: float(weights_arr[0]), 1: float(weights_arr[1])}

    def _load_sample(path_tensor, label_tensor, augment: bool):
        rgb, ela = tf.py_function(
            func=lambda p: _compute_ela_tensor_from_path(p.numpy(), image_size),
            inp=[path_tensor],
            Tout=[tf.float32, tf.float32],
        )
        rgb.set_shape((*image_size, 3))
        ela.set_shape((*image_size, 3))

        if augment:
            if tf.random.uniform(()) > 0.5:
                rgb = tf.image.flip_left_flip(rgb) if hasattr(tf.image, 'flip_left_flip') else tf.image.flip_left_right(rgb)
                ela = tf.image.flip_left_right(ela)
        return (rgb, ela), tf.cast(label_tensor, tf.float32)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
        .shuffle(min(len(train_paths), 2048), seed=42)
        .map(lambda p, y: _load_sample(p, y, augment=True), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
        .map(lambda p, y: _load_sample(p, y, augment=False), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds, val_labels, class_weights


def _find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, dict[str, float]]:
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.25, 0.75, 51):
        preds = (y_probs >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(thresh)

    final_preds = (y_probs >= best_thresh).astype(int)
    metrics = {
        'val_auc': round(float(roc_auc_score(y_true, y_probs)), 4),
        'val_f1': round(best_f1, 4),
        'val_precision': round(float(precision_score(y_true, final_preds, zero_division=0)), 4),
        'val_recall': round(float(recall_score(y_true, final_preds, zero_division=0)), 4),
    }
    return round(best_thresh, 3), metrics


def _save_training_plot(history_1, history_2, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    acc = history_1.history.get('accuracy', []) + history_2.history.get('accuracy', [])
    val_acc = history_1.history.get('val_accuracy', []) + history_2.history.get('val_accuracy', [])
    loss = history_1.history.get('loss', []) + history_2.history.get('loss', [])
    val_loss = history_1.history.get('val_loss', []) + history_2.history.get('val_loss', [])

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Train Acc')
    plt.plot(val_acc, label='Val Acc')
    plt.axvline(len(history_1.history.get('accuracy', [])) - 1, color='gray', linestyle='--', label='Fine-tune start')
    plt.title('Dual-Stream Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Train Loss')
    plt.plot(val_loss, label='Val Loss')
    plt.axvline(len(history_1.history.get('loss', [])) - 1, color='gray', linestyle='--', label='Fine-tune start')
    plt.title('Dual-Stream Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(str(output_path))
    plt.close()


def train_pipeline(
    authentic_dir: str,
    tampered_dir: str,
    backbone: BackboneName = 'efficientnet_b0',
    warmup_epochs: int = 8,
    finetune_epochs: int = 12,
    batch_size: int = 32,
    output_path: str | Path = DEFAULT_MODEL_PATH,
) -> None:
    import tensorflow as tf

    image_size = (224, 224)
    train_ds, val_ds, val_labels, class_weights = build_dual_stream_datasets(
        authentic_dir,
        tampered_dir,
        image_size=image_size,
        batch_size=batch_size,
    )

    save_target = Path(output_path)
    save_target.parent.mkdir(parents=True, exist_ok=True)

    model = build_dual_stream_model(
        input_shape=(*image_size, 3),
        backbone_name=backbone,
        learning_rate=1e-3,
    )

    callbacks_phase1 = [
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
    ]
    print(f'Phase 1: Warmup training ({backbone} frozen) for up to {warmup_epochs} epochs...')
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        class_weight=class_weights,
        callbacks=callbacks_phase1,
    )

    unfreeze_backbone_for_finetuning(model, unfreeze_last_n=30, learning_rate=1e-5)
    callbacks_phase2 = [
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(save_target),
            monitor='val_auc',
            mode='max',
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
    ]
    print(f'Phase 2: Fine-tuning top layers for up to {finetune_epochs} epochs...')
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        class_weight=class_weights,
        callbacks=callbacks_phase2,
    )

    model.save(str(save_target))

    val_probs = model.predict(val_ds, verbose=0).ravel()
    optimal_threshold, eval_metrics = _find_optimal_threshold(np.array(val_labels), val_probs)

    metadata = {
        'model_version': f'dual-stream-{backbone}-v1',
        'backbone': backbone,
        'dual_stream': True,
        'input_size': list(image_size),
        'optimal_threshold': optimal_threshold,
        'temperature': 1.0,
        'metrics': eval_metrics,
    }
    metadata_path = save_target.with_name(DEFAULT_METADATA_PATH.name)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    _save_training_plot(h1, h2, save_target.parent / 'training_history.png')

    print('Training complete:', json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train TrueFrame AI Dual-Stream Forgery Detector.')
    parser.add_argument('--authentic-dir', required=True, help='Directory of authentic images.')
    parser.add_argument('--tampered-dir', required=True, help='Directory of tampered images.')
    parser.add_argument(
        '--backbone',
        choices=['efficientnet_b0', 'resnet50v2'],
        default='efficientnet_b0',
        help='Pretrained RGB backbone architecture.',
    )
    parser.add_argument('--warmup-epochs', type=int, default=8, help='Frozen backbone warmup epochs.')
    parser.add_argument('--finetune-epochs', type=int, default=12, help='Fine-tuning epochs.')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size.')
    parser.add_argument('--output', default=str(DEFAULT_MODEL_PATH), help='Output .keras file path.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_pipeline(
        authentic_dir=args.authentic_dir,
        tampered_dir=args.tampered_dir,
        backbone=args.backbone,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        output_path=args.output,
    )
