import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from behavioral_model import IndividualBehaviorModel
from evaluation import calibrate_threshold, evaluate_scores
from feature_pipeline import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_session_windows,
)
from model_store import atomic_save_joblib, atomic_write_json


MIN_SESSIONS_FOR_INDEPENDENT_EVALUATION = 5
MIN_TRAINING_SAMPLES = 10


def session_sort_key(path):
    match = re.search(r"_session_(\d+)$", path.name)
    return int(match.group(1)) if match else 10**12


def cache_session(args):
    participant_id, session_dir, cache_dir, window_size, stride = args
    session_dir = Path(session_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{session_dir.name}_w{window_size}_s{stride}.npz"
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                features = cache["features"]
            if features.shape[1:] == (len(FEATURE_NAMES),):
                return participant_id, session_dir.name, features
        except (OSError, ValueError, KeyError):
            cache_path.unlink(missing_ok=True)

    features = extract_session_windows(
        session_dir / "preprocessed",
        window_size=window_size,
        stride=stride,
    )
    if len(features):
        temporary = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, features=features)
        temporary.replace(cache_path)
    return participant_id, session_dir.name, features


def discover_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    participants = {}
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    for participant in sorted(
        path for path in dataset_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"\d+", path.name)
    ):
        sessions = sorted(
            (
                path for path in participant.rglob("*")
                if path.is_dir()
                and (path / "preprocessed").is_dir()
                and re.search(r"_session_\d+$", path.name)
            ),
            key=session_sort_key,
        )
        if sessions:
            participants[participant.name] = sessions
    return participants


def _session_partitions(sessions):
    count = len(sessions)
    if count < MIN_SESSIONS_FOR_INDEPENDENT_EVALUATION:
        return None
    train_end = min(max(1, int(count * 0.6)), count - 3)
    validation_count = max(1, int(count * 0.15))
    calibration_count = max(1, int(count * 0.1))
    validation_end = train_end + validation_count
    calibration_end = validation_end + calibration_count
    if calibration_end >= count:
        calibration_end = count - 1
        validation_end = calibration_end - 1
    return {
        "train": sessions[:train_end],
        "validation": sessions[train_end:validation_end],
        "calibration": sessions[validation_end:calibration_end],
        "test": sessions[calibration_end:],
    }


def _join_session_windows(sessions):
    arrays = [windows for _, windows in sessions if len(windows)]
    return np.concatenate(arrays) if arrays else np.empty((0, len(FEATURE_NAMES)))


def _session_group_labels(sessions, participant_id):
    labels = [
        np.full(len(windows), f"{participant_id}:{name}", dtype=str)
        for name, windows in sessions
        if len(windows)
    ]
    return np.concatenate(labels) if labels else np.empty(0, dtype=str)


def _other_participant_data(all_splits, participant_id, partition):
    sessions = [
        (f"{other_id}:{name}", windows)
        for other_id, split in all_splits.items()
        if other_id != participant_id
        for name, windows in split[partition]
        if len(windows)
    ]
    return _join_session_windows(sessions), _session_group_labels(sessions, "impostor")


def _fit_profile(
    participant_id, split, all_splits, output_dir, window_size, window_stride
):
    training = _join_session_windows(split["train"])
    validation = _join_session_windows(split["validation"])
    calibration = _join_session_windows(split["calibration"])
    test = _join_session_windows(split["test"])
    if len(training) < MIN_TRAINING_SAMPLES or not len(calibration) or not len(test):
        return None, {
            "participant_id": participant_id,
            "status": "skipped_insufficient_partition_windows",
            "training_windows": int(len(training)),
            "calibration_windows": int(len(calibration)),
            "test_windows": int(len(test)),
        }

    other_validation, _ = _other_participant_data(
        all_splits, participant_id, "validation"
    )
    other_calibration, _ = _other_participant_data(
        all_splits, participant_id, "calibration"
    )
    other_test, impostor_test_groups = _other_participant_data(
        all_splits, participant_id, "test"
    )

    candidate_reports = {}
    inference_results = {}
    candidates = []
    for algorithm in IndividualBehaviorModel.SUPPORTED:
        started = time.perf_counter()
        try:
            model = IndividualBehaviorModel(algorithm=algorithm).fit(training)
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            candidate_reports[algorithm] = {"status": "failed", "error": str(error)}
            continue
        fit_seconds = time.perf_counter() - started

        validation_scores = model.anomaly_scores(validation)
        impostor_validation_scores = (
            model.anomaly_scores(other_validation)
            if len(other_validation) else np.empty(0)
        )
        validation_threshold = (
            float(np.percentile(validation_scores, 95))
            if len(validation_scores) else float(model.threshold)
        )
        report = evaluate_scores(
            validation_scores,
            impostor_validation_scores,
            validation_threshold,
        )
        candidate_reports[algorithm] = report

        sample = np.ascontiguousarray(validation[:1] if len(validation) else training[:1])
        latencies = []
        for _ in range(50):
            started = time.perf_counter()
            model.anomaly_scores(sample)
            latencies.append((time.perf_counter() - started) * 1000)
        inference_results[algorithm] = {
            "fit_seconds": fit_seconds,
            "mean_inference_ms": float(np.mean(latencies)),
            "p95_inference_ms": float(np.percentile(latencies, 95)),
        }
        selection_key = (
            report["equal_error_rate"]
            if report["equal_error_rate"] is not None
            else 1.0,
            float(np.mean(latencies)),
        )
        candidates.append((selection_key, algorithm, model))

    if not candidates:
        return None, {"participant_id": participant_id, "status": "model_selection_failed"}
    _, selected_algorithm, selected_model = min(candidates, key=lambda item: item[0])

    genuine_calibration_scores = selected_model.anomaly_scores(calibration)
    impostor_calibration_scores = (
        selected_model.anomaly_scores(other_calibration)
        if len(other_calibration) else np.empty(0)
    )
    if len(impostor_calibration_scores):
        threshold = calibrate_threshold(
            genuine_calibration_scores, impostor_calibration_scores
        )
        calibration_status = "genuine_and_impostor_sessions"
    else:
        threshold = float(np.percentile(genuine_calibration_scores, 95))
        calibration_status = "genuine_only_no_impostor_participants"
    selected_model.threshold = threshold

    genuine_test_scores = selected_model.anomaly_scores(test)
    impostor_test_scores = (
        selected_model.anomaly_scores(other_test)
        if len(other_test) else np.empty(0)
    )
    evaluation = evaluate_scores(
        genuine_test_scores,
        impostor_test_scores,
        threshold,
        genuine_groups=_session_group_labels(split["test"], participant_id),
        impostor_groups=impostor_test_groups,
    )

    profile_dir = output_dir / participant_id
    profile_dir.mkdir(parents=True, exist_ok=True)
    model_file = f"{selected_algorithm}.joblib"
    model_path = profile_dir / model_file
    model_hash = atomic_save_joblib(model_path, selected_model)
    metadata = {
        "participant_id": participant_id,
        "algorithm": selected_algorithm,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "window_size": window_size,
        "window_stride": window_stride,
        "training_sessions": [name for name, _ in split["train"]],
        "validation_sessions": [name for name, _ in split["validation"]],
        "calibration_sessions": [name for name, _ in split["calibration"]],
        "test_sessions": [name for name, _ in split["test"]],
        "model_file": model_file,
        "model_sha256": model_hash,
        "threshold": threshold,
        "calibration_status": calibration_status,
        "evaluation": evaluation,
        "validation_model_comparison": candidate_reports,
        "inference_benchmark": inference_results,
        "split_method": "chronological_session_disjoint_train_validation_calibration_test",
        "evaluation_status": (
            "independent_test"
            if len(impostor_test_scores)
            else "independent_genuine_test_only_no_impostor_participants"
        ),
    }
    atomic_write_json(profile_dir / "profile.json", metadata, envelope=True)
    return metadata, {
        "participant_id": participant_id,
        "status": "trained",
        "algorithm": selected_algorithm,
        "eer": evaluation["equal_error_rate"],
        "evaluation_status": metadata["evaluation_status"],
    }


def main():
    parser = argparse.ArgumentParser(description="Train individual multimodal behavioral profiles")
    parser.add_argument("--dataset", type=Path, default=Path("public_dataset"))
    parser.add_argument("--output", type=Path, default=Path("trained_profiles"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--window-stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    args = parser.parse_args()

    if not os.getenv("MODEL_MANIFEST_HMAC_KEY"):
        raise RuntimeError("MODEL_MANIFEST_HMAC_KEY is required")
    if args.window_size < 2 or args.window_stride < 1:
        raise ValueError("window-size must be at least two and window-stride must be positive")
    if args.workers < 1:
        raise ValueError("workers must be at least one")

    participants = discover_dataset(args.dataset)
    if not participants:
        raise ValueError("No preprocessed participant/session directories found")

    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output / ".feature_cache"
    jobs = [
        (participant_id, session_dir, cache_dir / participant_id, args.window_size, args.window_stride)
        for participant_id, session_dirs in participants.items()
        for session_dir in session_dirs
    ]
    session_payloads = {participant_id: [] for participant_id in participants}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as executor:
        futures = [executor.submit(cache_session, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            participant_id, session_name, features = future.result()
            if len(features):
                session_payloads[participant_id].append((session_name, features))
            if index % 100 == 0 or index == len(futures):
                print(f"Extracted {index}/{len(futures)} sessions", flush=True)

    splits = {}
    for participant_id, sessions in session_payloads.items():
        sessions.sort(
            key=lambda item: session_sort_key(args.dataset / participant_id / item[0])
        )
        partitioned = _session_partitions(sessions)
        if partitioned is not None:
            splits[participant_id] = partitioned

    if not splits:
        raise ValueError(
            "No participant has five usable sessions for independent evaluation"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    profiles = []
    skipped_count = 0
    split_names = tuple(splits)
    for index, participant_id in enumerate(sorted(split_names), start=1):
        metadata, status = _fit_profile(
            participant_id,
            splits[participant_id],
            splits,
            args.output,
            args.window_size,
            args.window_stride,
        )
        if metadata:
            profiles.append(metadata)
        else:
            skipped_count += 1
        print(f"[{index}/{len(split_names)}] {status}", flush=True)

    manifest = {
        "methodology": "chronological_session_disjoint_train_validation_calibration_test",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "participant_count": len(participants),
        "trained_participant_count": len(profiles),
        "skipped_participant_count": len(participants) - len(profiles),
        "feature_names": list(FEATURE_NAMES),
        "window_size": args.window_size,
        "window_stride": args.window_stride,
        "minimum_training_sessions": MIN_SESSIONS_FOR_INDEPENDENT_EVALUATION,
        "raw_files_used": 0,
        "profiles": profiles,
        "evaluation_limitations": (
            ["No independent impostor participants available for some profiles."]
            if any(
                item["evaluation_status"] != "independent_test"
                for item in profiles
            )
            else []
        ),
    }
    atomic_write_json(args.output / "profiles.json", manifest, envelope=True)
    print(
        f"Training complete: {len(profiles)} trained, "
        f"{len(participants) - len(profiles)} skipped. "
        f"Manifest: {args.output / 'profiles.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
