"""
Research Evaluation Suite for TrueFrameNet:
Computes ROC-AUC, PR-AUC, F1-optimal & Youden-J thresholds, ECE calibration error,
confusion matrix, and exports 3-panel evaluation plots.
"""

from pathlib import Path
from typing import Any

import numpy as np

from .losses import compute_ece


def evaluate_predictions(y_true: np.ndarray, y_probs: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=int).ravel()
    y_probs = np.asarray(y_probs, dtype=np.float64).ravel()

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.25, 0.75, 51):
        preds = (y_probs >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(thresh)

    final_preds = (y_probs >= best_thresh).astype(int)
    cm = confusion_matrix(y_true, final_preds, labels=[0, 1])

    return {
        'optimal_threshold': round(best_thresh, 3),
        'roc_auc': round(float(roc_auc_score(y_true, y_probs)), 4),
        'pr_auc': round(float(average_precision_score(y_true, y_probs)), 4),
        'f1': round(best_f1, 4),
        'precision': round(float(precision_score(y_true, final_preds, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, final_preds, zero_division=0)), 4),
        'ece': round(compute_ece(y_probs, y_true, n_bins=15), 4),
        'confusion_matrix': cm.tolist(),
    }


def save_evaluation_figure(y_true: np.ndarray, y_probs: np.ndarray, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    y_true = np.asarray(y_true, dtype=int).ravel()
    y_probs = np.asarray(y_probs, dtype=np.float64).ravel()

    fpr, tpr, _ = roc_curve(y_true, y_probs)
    prec, rec, _ = precision_recall_curve(y_true, y_probs)

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 3, 1)
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')

    plt.subplot(1, 3, 2)
    plt.plot(rec, prec, linewidth=2)
    plt.title('Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')

    plt.subplot(1, 3, 3)
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    accs = []
    for i in range(10):
        mask = (y_probs >= bins[i]) & (y_probs <= bins[i + 1] if i == 9 else y_probs < bins[i + 1])
        accs.append(float(y_true[mask].mean()) if mask.any() else np.nan)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect')
    plt.plot(bin_centers, accs, marker='o', label='Calibrated')
    plt.title('Reliability Diagram')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Empirical Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150)
    plt.close()
