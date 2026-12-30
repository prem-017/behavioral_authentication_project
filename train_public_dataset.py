import argparse
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from behavioral_model import BehavioralAutoencoder
from evaluation import calibrate_threshold, evaluate_scores
from feature_pipeline import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_session_windows,
)
from model_store import atomic_write_json


BASE = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE / "public_dataset"
DEFAULT_OUTPUT = BASE / "trained_models"
WINDOW_SIZE = DEFAULT_WINDOW_SIZE
WINDOW_STRIDE = DEFAULT_WINDOW_STRIDE
MIN_TRAINING_WINDOWS = 20
MIN_SESSIONS_FOR_INDEPENDENT_EVALUATION = 5
DEFAULT_WORKERS = max(1, min(8, os.cpu_count() or 1))


def _session_sort_key(session_dir):
    match = re.search(r"_session_(\d+)$", session_dir.name)
    return (0, int(match.group(1))) if match else (1, session_dir.name)


def extract_session_features(session_dir, window_size=WINDOW_SIZE, stride=None):
    if stride is None:
        stride = max(1, window_size // 2)
    return extract_session_windows(
        Path(session_dir) / "preprocessed",
        window_size=window_size,
        stride=stride,
    )


def _read_cached_session_features(session_dir, window_size, stride, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{session_dir.name}_w{window_size}_s{stride}.npz"
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                features = cache["features"]
            if features.shape[1:] == (len(FEATURE_NAMES),):
                return features
        except (OSError, ValueError, KeyError):
            cache_path.unlink(missing_ok=True)

    try:
        features = extract_session_features(session_dir, window_size, stride)
    except (OSError, ValueError):
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    if len(features):
        temporary_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary_path, features=features)
        temporary_path.replace(cache_path)
    return features


def _partition_sessions(sessions):
    count = len(sessions)
    if count < MIN_SESSIONS_FOR_INDEPENDENT_EVALUATION:
        return None
    train_end = min(max(1, int(count * 0.6)), count - 3)
    validation_count = max(1, math.floor(count * 0.15))
    calibration_count = max(1, math.floor(count * 0.1))
    validation_end = train_end + validation_count
    calibration_end = validation_end + calibration_count
    if calibration_end >= count:
        calibration_end = count - 1
        validation_end = calibration_end - 1
    return (
        sessions[:train_end],
        sessions[train_end:validation_end],
        sessions[validation_end:calibration_end],
        sessions[calibration_end:],
    )


def _train_participant(args):
    (
        user_index,
        participant_count,
        user_dir,
        window_size,
        stride,
        cache_dir,
    ) = args
    session_dirs = sorted(
        (
            path for path in user_dir.rglob("*_session_*")
            if path.is_dir() and re.fullmatch(r"\d+_session_\d+", path.name)
        ),
        key=_session_sort_key,
    )
    sessions = []
    participant_cache = cache_dir / user_dir.name
    for session_dir in session_dirs:
        features = _read_cached_session_features(
            session_dir, window_size, stride, participant_cache
        )
        if len(features):
            sessions.append((session_dir.name, features))

    partitions = _partition_sessions(sessions)
    if partitions is None:
        return None, None, None, None, None, (
            f"[{user_index}/{participant_count}] {user_dir.name}: skipped "
            "(fewer than five usable sessions; independent evaluation unavailable)"
        )
    training_sessions, validation_sessions, calibration_sessions, test_sessions = partitions
    training = np.concatenate([features for _, features in training_sessions])
    calibration = np.concatenate([features for _, features in calibration_sessions])
    test = np.concatenate([features for _, features in test_sessions])
    test_groups = np.concatenate(
        [
            np.full(len(features), f"{user_dir.name}:{name}", dtype=str)
            for name, features in test_sessions
        ]
    )
    if len(training) < MIN_TRAINING_WINDOWS:
        return None, None, None, None, None, (
            f"[{user_index}/{participant_count}] {user_dir.name}: skipped "
            f"(only {len(training)} training windows)"
        )
    if not len(calibration) or not len(test):
        return None, None, None, None, None, (
            f"[{user_index}/{participant_count}] {user_dir.name}: skipped "
            "(calibration or independent test partition is empty)"
        )

    model = BehavioralAutoencoder().fit(training)
    profile = {
        "participant_id": user_dir.name,
        "algorithm": "shrinkage_mahalanobis",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "window_size": window_size,
        "window_stride": stride,
        "training_sessions": [name for name, _ in training_sessions],
        "validation_sessions": [name for name, _ in validation_sessions],
        "calibration_sessions": [name for name, _ in calibration_sessions],
        "test_sessions": [name for name, _ in test_sessions],
        "training_windows": int(len(training)),
        "validation_windows": int(sum(len(data) for _, data in validation_sessions)),
        "calibration_windows": int(len(calibration)),
        "test_windows": int(len(test)),
        "evaluation_status": "awaiting_cross-participant calibration and test",
    }
    return profile, model, calibration, test, test_groups, (
        f"[{user_index}/{participant_count}] {user_dir.name}: "
        f"{len(training)} training windows, {len(calibration)} calibration windows, "
        f"{len(test)} independent test windows"
    )


def train_dataset(
    dataset_dir=DEFAULT_DATASET,
    output_dir=DEFAULT_OUTPUT,
    window_size=WINDOW_SIZE,
    workers=DEFAULT_WORKERS,
    stride=None,
):
    if not os.getenv("MODEL_MANIFEST_HMAC_KEY"):
        raise RuntimeError("MODEL_MANIFEST_HMAC_KEY is required to sign trained models")
    if stride is None:
        stride = max(1, window_size // 2)
    if window_size < 2 or stride < 1:
        raise ValueError("window_size must be at least two and stride must be positive")
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    user_dirs = sorted(
        path for path in dataset_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"\d+", path.name)
    )
    if not user_dirs:
        raise ValueError(f"No participant directories found in {dataset_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / ".feature_cache"
    worker_count = max(1, min(int(workers), len(user_dirs)))
    jobs = [
        (index, len(user_dirs), user_dir, window_size, stride, cache_dir)
        for index, user_dir in enumerate(user_dirs, start=1)
    ]

    trained = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        for result in executor.map(_train_participant, jobs):
            profile, model, calibration, test, test_groups, message = result
            print(message, flush=True)
            if profile is not None:
                trained.append((profile, model, calibration, test, test_groups))
    if not trained:
        raise ValueError(
            "No participant had enough sessions and windows for independent evaluation"
        )

    profiles = []
    for profile, model, calibration, test, test_groups in trained:
        other_calibration = [
            data for other, _, data, _, _ in trained
            if other["participant_id"] != profile["participant_id"] and len(data)
        ]
        other_test = [
            data for other, _, _, data, _ in trained
            if other["participant_id"] != profile["participant_id"] and len(data)
        ]
        other_test_groups = [
            groups for other, _, _, _, groups in trained
            if other["participant_id"] != profile["participant_id"] and len(groups)
        ]
        impostor_calibration = (
            np.concatenate(other_calibration)
            if other_calibration else np.empty((0, len(FEATURE_NAMES)))
        )
        impostor_test = (
            np.concatenate(other_test)
            if other_test else np.empty((0, len(FEATURE_NAMES)))
        )
        impostor_groups = (
            np.concatenate(other_test_groups)
            if other_test_groups else np.empty(0, dtype=str)
        )
        genuine_calibration_scores = model.anomaly_scores(calibration)
        impostor_calibration_scores = (
            model.anomaly_scores(impostor_calibration)
            if len(impostor_calibration) else np.empty(0)
        )
        if len(impostor_calibration_scores):
            threshold = calibrate_threshold(
                genuine_calibration_scores, impostor_calibration_scores
            )
            profile["calibration_status"] = "genuine_and_impostor_sessions"
        else:
            threshold = float(np.percentile(genuine_calibration_scores, 95))
            profile["calibration_status"] = "genuine_only_no_impostor_participants"
        model.threshold = threshold

        model_path = output_dir / f"{profile['participant_id']}.json"
        atomic_write_json(
            model_path,
            {
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "feature_names": list(FEATURE_NAMES),
                "window_size": window_size,
                "window_stride": stride,
                "model": model.to_json(),
            },
        )
        genuine_test_scores = model.anomaly_scores(test)
        impostor_test_scores = (
            model.anomaly_scores(impostor_test)
            if len(impostor_test) else np.empty(0)
        )
        report = evaluate_scores(
            genuine_test_scores,
            impostor_test_scores,
            threshold,
            genuine_groups=test_groups,
            impostor_groups=impostor_groups,
        )
        profile.update(
            {
                "model_file": model_path.name,
                "threshold": threshold,
                "evaluation": report,
                "evaluation_status": (
                    "independent_test"
                    if len(impostor_test_scores)
                    else "independent_genuine_test_only_no_impostor_participants"
                ),
            }
        )
        profiles.append(profile)

    manifest_path = output_dir / "profiles.json"
    atomic_write_json(
        manifest_path,
        {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "window_size": window_size,
            "window_stride": stride,
            "evaluation_methodology": (
                "chronological session-disjoint training, model-selection, "
                "calibration, and independent testing"
            ),
            "profiles": profiles,
        },
    )
    print(f"Trained {len(profiles)} participant profiles. Manifest: {manifest_path}", flush=True)
    return profiles


def main():
    parser = argparse.ArgumentParser(
        description="Train one behavioral-authentication model per public_dataset participant."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument(
        "--window-stride",
        type=int,
        default=WINDOW_STRIDE,
        help="Number of rows between overlapping windows.",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    train_dataset(
        args.dataset,
        args.output,
        args.window_size,
        args.workers,
        args.window_stride,
    )


if __name__ == "__main__":
    main()
