import argparse
import csv
import json
import math
import re
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from behavioral_model import BehavioralAutoencoder
from model_store import atomic_write_json, read_verified_json
from dataset_timestamps import read_timestamped_csv, align_two_streams


BASE = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE / "public_dataset"
DEFAULT_OUTPUT = BASE / "trained_models"
FEATURE_NAMES = (
    "accel_magnitude_mean",
    "accel_magnitude_std",
    "gyro_magnitude_mean",
    "gyro_magnitude_std",
    "accel_jerk_rms",
)
WINDOW_SIZE = 256
MIN_TRAINING_WINDOWS = 20
EVALUATION_SAMPLES = 32
DEFAULT_WORKERS = max(1, min(8, os.cpu_count() or 1))


def _vector_from_row(row):
    try:
        values = np.array([float(row[axis]) for axis in ("x", "y", "z")])
    except (KeyError, TypeError, ValueError):
        return None
    return values if np.isfinite(values).all() else None


def _window_features(accel, gyro):
    accel_magnitude = np.linalg.norm(accel, axis=1)
    gyro_magnitude = np.linalg.norm(gyro, axis=1)
    accel_jerk = np.diff(accel_magnitude)
    return np.array([
        np.mean(accel_magnitude),
        np.std(accel_magnitude),
        np.mean(gyro_magnitude),
        np.std(gyro_magnitude),
        np.sqrt(np.mean(np.square(accel_jerk))),
    ], dtype=float)


def extract_session_features(session_dir, window_size=WINDOW_SIZE):
    if window_size < 2:
        raise ValueError("window_size must be at least 2")

    sensor_dir = session_dir / "preprocessed"
    if not (sensor_dir / "Accelerometer.csv").is_file() or not (sensor_dir / "Gyroscope.csv").is_file():
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    if sensor_dir is None:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    accel_path = sensor_dir / "Accelerometer.csv"
    gyro_path = sensor_dir / "Gyroscope.csv"

    features = []
    accel_window = []
    gyro_window = []
    accel_rows = read_timestamped_csv(accel_path)
    gyro_rows = read_timestamped_csv(gyro_path)
    accel_aligned, gyro_aligned = align_two_streams(accel_rows, gyro_rows, max_jitter_ms=50.0)
    for accel, gyro in zip(accel_aligned, gyro_aligned):
        accel_window.append(accel)
        gyro_window.append(gyro)
        if len(accel_window) == window_size:
            features.append(_window_features(
                np.asarray(accel_window),
                np.asarray(gyro_window),
            ))
            accel_window.clear()
            gyro_window.clear()

    return np.asarray(features, dtype=float).reshape(-1, len(FEATURE_NAMES))


def _session_sort_key(session_dir):
    match = re.search(r"_session_(\d+)$", session_dir.name)
    return (0, int(match.group(1))) if match else (1, session_dir.name)


def _atomic_model(model, model_path):
    atomic_write_json(model_path, model.to_json(), envelope=True)


def _read_cached_session_features(session_dir, window_size, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{session_dir.name}.npz"
    if cache_path.is_file():
        try:
            features = np.load(cache_path, allow_pickle=False)["features"]
            if features.shape[1:] == (len(FEATURE_NAMES),):
                return features
        except (OSError, ValueError, KeyError):
            cache_path.unlink(missing_ok=True)

    features = extract_session_features(session_dir, window_size)
    if len(features):
        temporary_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary_path, features=features)
        temporary_path.replace(cache_path)
    return features


def _train_participant(args):
    user_index, participant_count, user_dir, output_dir, window_size, cache_dir = args
    sessions = []
    session_dirs = sorted(
        (
            path for path in user_dir.rglob("*_session_*")
            if path.is_dir() and re.fullmatch(r"\d+_session_\d+", path.name)
        ),
        key=_session_sort_key,
    )
    participant_cache = cache_dir / user_dir.name
    for session_dir in session_dirs:
        session_features = _read_cached_session_features(
            session_dir, window_size, participant_cache
        )
        if len(session_features):
            sessions.append((session_dir.name, session_features))

    if not sessions:
        return None, (
            f"[{user_index}/{participant_count}] {user_dir.name}: "
            "skipped (no sensor windows)"
        )

    if len(sessions) > 1:
        validation_count = max(1, math.ceil(len(sessions) * 0.2))
        training_sessions = sessions[:-validation_count]
        validation_sessions = sessions[-validation_count:]
        training = np.concatenate([features for _, features in training_sessions])
        validation = np.concatenate([features for _, features in validation_sessions])
    else:
        session_name, all_features = sessions[0]
        split_at = int(len(all_features) * 0.8)
        training = all_features[:split_at]
        validation = all_features[split_at:]
        training_sessions = [(session_name, training)] if len(training) else []
        validation_sessions = [(session_name, validation)] if len(validation) else []

    if len(training) < MIN_TRAINING_WINDOWS:
        return None, (
            f"[{user_index}/{participant_count}] {user_dir.name}: skipped "
            f"(only {len(training)} training windows)"
        )

    model = BehavioralAutoencoder().fit(training)
    validation_rate = None
    evaluation_samples = []
    if len(validation):
        validation_rate = float(np.mean(model.predict(validation) == 1))
        sample_count = min(EVALUATION_SAMPLES, len(validation))
        sample_indices = np.random.default_rng(42).choice(
            len(validation), size=sample_count, replace=False
        )
        evaluation_samples = validation[sample_indices].round(8).tolist()

    model_path = output_dir / f"{user_dir.name}.json"
    _atomic_model(model, model_path)
    profile = {
        "participant_id": user_dir.name,
        "model_file": model_path.name,
        "feature_names": list(FEATURE_NAMES),
        "training_sessions": [name for name, _ in training_sessions],
        "training_windows": int(len(training)),
        "validation_sessions": [name for name, _ in validation_sessions],
        "validation_windows": int(len(validation)),
        "genuine_acceptance_rate": validation_rate,
        "evaluation_samples": evaluation_samples,
    }
    accepted = "n/a" if validation_rate is None else f"{validation_rate:.1%}"
    return profile, (
        f"[{user_index}/{participant_count}] {user_dir.name}: "
        f"{len(training)} training windows, {len(validation)} held-out windows, "
        f"genuine acceptance {accepted}"
    )


def train_dataset(
    dataset_dir=DEFAULT_DATASET,
    output_dir=DEFAULT_OUTPUT,
    window_size=WINDOW_SIZE,
    workers=DEFAULT_WORKERS,
):
    if not os.getenv("MODEL_MANIFEST_HMAC_KEY"):
        raise RuntimeError("MODEL_MANIFEST_HMAC_KEY is required to sign trained models")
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
    profiles = []
    cache_dir = output_dir / ".feature_cache" / f"window_{window_size}"
    worker_count = max(1, min(int(workers), len(user_dirs)))

    jobs = [
        (index, len(user_dirs), user_dir, output_dir, window_size, cache_dir)
        for index, user_dir in enumerate(user_dirs, start=1)
    ]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        results = executor.map(_train_participant, jobs)
        for profile, message in results:
            print(message, flush=True)
            if profile is not None:
                profiles.append(profile)

    if not profiles:
        raise ValueError("No participant had enough sensor data to train a model")

    if len(profiles) > 1:
        for profile in profiles:
            other_samples = [
                sample
                for other_profile in profiles
                if other_profile["participant_id"] != profile["participant_id"]
                for sample in other_profile["evaluation_samples"]
            ]
            if not other_samples:
                profile["impostor_acceptance_rate"] = None
                continue
            payload = read_verified_json(output_dir / profile["model_file"])
            model = BehavioralAutoencoder.from_json(payload)
            profile["impostor_acceptance_rate"] = float(
                np.mean(model.predict(np.asarray(other_samples, dtype=float)) == 1)
            )
    else:
        profiles[0]["impostor_acceptance_rate"] = None

    manifest_path = output_dir / "profiles.json"
    manifest_payload = {
        "feature_names": list(FEATURE_NAMES),
        "window_size": window_size,
        "profiles": profiles,
    }
    manifest_path = output_dir / "profiles.json"
    atomic_write_json(manifest_path, manifest_payload, envelope=True)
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
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of participant training processes (default: up to 8).",
    )
    args = parser.parse_args()
    train_dataset(args.dataset, args.output, args.window_size, args.workers)


if __name__ == "__main__":
    main()
