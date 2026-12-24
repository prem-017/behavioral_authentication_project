import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def eer_from_scores(genuine_scores, impostor_scores):
    genuine = np.asarray(genuine_scores, dtype=float)
    impostor = np.asarray(impostor_scores, dtype=float)
    y_true = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    scores = np.concatenate([-genuine, -impostor])
    if not len(genuine) or not len(impostor) or not len(np.unique(scores)):
        return 0.5
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, scores)
    false_negative_rate = 1 - true_positive_rate
    index = int(np.argmin(np.abs(false_positive_rate - false_negative_rate)))
    return float((false_positive_rate[index] + false_negative_rate[index]) / 2)


def evaluate_scores(genuine_scores, impostor_scores, threshold, output_report=None):
    genuine = np.asarray(genuine_scores, dtype=float)
    impostor = np.asarray(impostor_scores, dtype=float)
    genuine_labels = np.ones(len(genuine), dtype=int)
    impostor_labels = np.zeros(len(impostor), dtype=int)
    y_true = np.concatenate([genuine_labels, impostor_labels])
    y_pred = np.concatenate([
        (genuine <= threshold).astype(int),
        (impostor <= threshold).astype(int),
    ])
    legitimate_scores = np.concatenate([genuine, impostor])
    try:
        auc = roc_auc_score(y_true, -legitimate_scores)
    except ValueError:
        auc = None

    report = {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_acceptance_rate": float(np.mean(impostor <= threshold)),
        "false_rejection_rate": float(np.mean(genuine > threshold)),
        "genuine_acceptance_rate": float(np.mean(genuine <= threshold)),
        "equal_error_rate": eer_from_scores(genuine, impostor),
        "roc_auc": None if auc is None else float(auc),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "threshold": float(threshold),
        "genuine_samples": int(len(genuine)),
        "impostor_samples": int(len(impostor)),
    }
    if output_report is not None:
        output = Path(output_report)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
