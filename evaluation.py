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


def _scores(values, label):
    result = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError(f"{label} scores must be finite")
    return result


def eer_from_scores(genuine_scores, impostor_scores):
    genuine = _scores(genuine_scores, "Genuine")
    impostor = _scores(impostor_scores, "Impostor")
    if not len(genuine) or not len(impostor):
        return None
    y_true = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    scores = np.concatenate([-genuine, -impostor])
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, scores)
    false_negative_rate = 1 - true_positive_rate
    index = int(np.argmin(np.abs(false_positive_rate - false_negative_rate)))
    return float((false_positive_rate[index] + false_negative_rate[index]) / 2)


def calibrate_threshold(genuine_scores, impostor_scores):
    genuine = _scores(genuine_scores, "Genuine")
    impostor = _scores(impostor_scores, "Impostor")
    if not len(genuine) or not len(impostor):
        raise ValueError("Both genuine and impostor calibration scores are required")
    values = np.unique(np.concatenate([genuine, impostor]))
    candidates = [np.nextafter(values[0], -np.inf)]
    candidates.extend((left + right) / 2 for left, right in zip(values, values[1:]))
    candidates.append(values[-1])

    def objective(threshold):
        far = float(np.mean(impostor <= threshold))
        frr = float(np.mean(genuine > threshold))
        return abs(far - frr), (far + frr) / 2, threshold

    return float(min(candidates, key=objective))


def session_cluster_interval(outcomes, groups, seed=42, bootstrap_samples=1000):
    values = np.asarray(outcomes, dtype=bool).reshape(-1)
    labels = np.asarray(groups, dtype=str).reshape(-1)
    if len(values) != len(labels):
        raise ValueError("Outcome and session-group counts must match")
    unique_groups = np.unique(labels)
    if len(unique_groups) < 2:
        return None
    grouped = [values[labels == group] for group in unique_groups]
    random = np.random.default_rng(seed)
    estimates = np.empty(bootstrap_samples, dtype=float)
    for index in range(bootstrap_samples):
        selected = random.integers(0, len(grouped), size=len(grouped))
        sample = np.concatenate([grouped[item] for item in selected])
        estimates[index] = float(np.mean(sample))
    return {
        "lower": float(np.percentile(estimates, 2.5)),
        "upper": float(np.percentile(estimates, 97.5)),
        "confidence_level": 0.95,
        "method": "session_cluster_bootstrap",
        "session_clusters": int(len(unique_groups)),
    }


def evaluate_scores(
    genuine_scores,
    impostor_scores,
    threshold,
    output_report=None,
    genuine_groups=None,
    impostor_groups=None,
):
    genuine = _scores(genuine_scores, "Genuine")
    impostor = _scores(impostor_scores, "Impostor")
    genuine_labels = np.ones(len(genuine), dtype=int)
    impostor_labels = np.zeros(len(impostor), dtype=int)
    y_true = np.concatenate([genuine_labels, impostor_labels])
    y_pred = np.concatenate([
        (genuine <= threshold).astype(int),
        (impostor <= threshold).astype(int),
    ])
    has_both_classes = bool(len(genuine) and len(impostor))
    auc = (
        roc_auc_score(y_true, np.concatenate([-genuine, -impostor]))
        if has_both_classes else None
    )

    far_count = int(np.sum(impostor <= threshold))
    frr_count = int(np.sum(genuine > threshold))
    far_interval = (
        session_cluster_interval(impostor <= threshold, impostor_groups)
        if impostor_groups is not None else None
    )
    frr_interval = (
        session_cluster_interval(genuine > threshold, genuine_groups)
        if genuine_groups is not None else None
    )
    report = {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "precision": (
            float(precision_score(y_true, y_pred, zero_division=0))
            if has_both_classes else None
        ),
        "recall": (
            float(recall_score(y_true, y_pred, zero_division=0))
            if has_both_classes else None
        ),
        "f1": (
            float(f1_score(y_true, y_pred, zero_division=0))
            if has_both_classes else None
        ),
        "false_acceptance_rate": (
            float(far_count / len(impostor)) if len(impostor) else None
        ),
        "false_rejection_rate": (
            float(frr_count / len(genuine)) if len(genuine) else None
        ),
        "false_acceptance_rate_95ci": far_interval,
        "false_rejection_rate_95ci": frr_interval,
        "genuine_acceptance_rate": (
            float(1 - frr_count / len(genuine)) if len(genuine) else None
        ),
        "equal_error_rate": eer_from_scores(genuine, impostor),
        "roc_auc": None if auc is None else float(auc),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "threshold": float(threshold),
        "genuine_samples": int(len(genuine)),
        "impostor_samples": int(len(impostor)),
        "evaluation_status": (
            "independent_test" if has_both_classes else "incomplete_missing_class"
        ),
        "confidence_interval_note": (
            "Intervals use session-cluster bootstrap; intervals are omitted when fewer than two test sessions are available."
        ),
    }
    if output_report is not None:
        output = Path(output_report)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
