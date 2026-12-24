import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from behavioral_model import IndividualBehaviorModel
from evaluation import evaluate_scores
from feature_extraction import extract_session_features
from model_store import atomic_save_joblib, atomic_write_json


MIN_TRAINING_SESSIONS = 3
MIN_TRAINING_SAMPLES = 10
DEFAULT_WINDOW_SIZE = 256


def session_sort_key(path):
    match = re.search(r"_session_(\d+)$", path.name)
    return int(match.group(1)) if match else 10**12


def cache_session(args):
    participant_id, session_dir, cache_dir = args
    session_dir = Path(session_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{participant_id}_{session_dir.name}.json"
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            return participant_id, session_dir.name, payload
        except (json.JSONDecodeError, OSError):
            cache_path.unlink(missing_ok=True)

    features = extract_session_features(session_dir / "preprocessed")
    cache_path.write_text(json.dumps(features, sort_keys=True), encoding="utf-8")
    return participant_id, session_dir.name, features


def discover_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    participants = {}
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


def align_feature_vectors(session_payloads, feature_names):
    return np.asarray([
        [payload.get(name, 0.0) for name in feature_names]
        for _, payload in session_payloads
    ], dtype=float)


def train_profile(participant_id, session_payloads, all_participant_payloads, feature_names,
                  output_dir, model_comparison):
    if len(session_payloads) < MIN_TRAINING_SESSIONS:
        return None, {
            "participant_id": participant_id,
            "status": "skipped_insufficient_sessions",
            "sessions": len(session_payloads),
        }

    split = max(MIN_TRAINING_SESSIONS - 1, int(len(session_payloads) * 0.8))
    split = min(split, len(session_payloads) - 1)
    training_payloads = session_payloads[:split]
    genuine_payloads = session_payloads[split:]
    training = align_feature_vectors(training_payloads, feature_names)
    genuine = align_feature_vectors(genuine_payloads, feature_names)

    if len(training) < MIN_TRAINING_SAMPLES:
        return None, {
            "participant_id": participant_id,
            "status": "skipped_insufficient_training_samples",
            "training_samples": int(len(training)),
            "training_sessions": len(training_payloads),
        }
    if len(genuine) < 1:
        return None, {
            "participant_id": participant_id,
            "status": "skipped_insufficient_validation_samples",
            "validation_sessions": len(genuine_payloads),
        }

    impostor_payloads = []
    for other_id, other_sessions in all_participant_payloads.items():
        if other_id == participant_id:
            continue
        impostor_payloads.extend(other_sessions[-1:])
    impostor = align_feature_vectors(impostor_payloads, feature_names) if impostor_payloads else np.empty((0, len(feature_names)))

    candidate_reports = {}
    inference_results = {}
    best = None
    for algorithm in IndividualBehaviorModel.SUPPORTED:
        started = time.perf_counter()
        try:
            model = IndividualBehaviorModel(algorithm=algorithm).fit(training)
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            candidate_reports[algorithm] = {
                "status": "failed",
                "error": str(error),
            }
            continue
        fit_seconds = time.perf_counter() - started
        genuine_scores = model.anomaly_scores(genuine)
        impostor_scores = model.anomaly_scores(impostor) if len(impostor) else np.empty(0)

        threshold = float(np.percentile(genuine_scores, 95))
        report = evaluate_scores(genuine_scores, impostor_scores, threshold)
        candidate_reports[algorithm] = report
        sample = np.ascontiguousarray(genuine[:1])
        latencies = []
        for _ in range(100):
            started = time.perf_counter()
            model.anomaly_scores(sample)
            latencies.append((time.perf_counter() - started) * 1000)
        inference_results[algorithm] = {
            "fit_seconds": fit_seconds,
            "mean_inference_ms": float(np.mean(latencies)),
            "p95_inference_ms": float(np.percentile(latencies, 95)),
        }

        selection_key = (
            report["equal_error_rate"] if report["equal_error_rate"] is not None else 1.0,
            np.mean(latencies),
        )
        if best is None or selection_key < best[0]:
            best = (selection_key, algorithm, model, report)

    if best is None:
        return None, {"participant_id": participant_id, "status": "model_selection_failed"}

    _, selected_algorithm, selected_model, selected_report = best
    profile_dir = output_dir / participant_id
    profile_dir.mkdir(parents=True, exist_ok=True)
    model_file = profile_dir / f"{selected_algorithm}.joblib"
    model_hash = atomic_save_joblib(model_file, selected_model)
    selected_model.threshold = float(np.percentile(selected_model.anomaly_scores(genuine), 95))
    model_hash = atomic_save_joblib(model_file, selected_model)

    metadata = {
        "participant_id": participant_id,
        "algorithm": selected_algorithm,
        "feature_names": feature_names,
        "training_sessions": [name for name, _ in training_payloads],
        "validation_sessions": [name for name, _ in genuine_payloads],
        "model_file": model_file.name,
        "model_sha256": model_hash,
        "threshold": selected_model.threshold,
        "evaluation": selected_report,
        "model_comparison": candidate_reports,
        "inference_benchmark": inference_results,
        "split_method": "earlier_sessions_training_later_sessions_validation",
    }
    atomic_write_json(profile_dir / "profile.json", metadata, envelope=True)
    model_comparison.append(metadata)
    return metadata, {
        "participant_id": participant_id,
        "status": "trained",
        "algorithm": selected_algorithm,
        "eer": selected_report["equal_error_rate"],
    }


def main():
    parser = argparse.ArgumentParser(description="Train individual multimodal behavioral profiles")
    parser.add_argument("--dataset", type=Path, default=Path("public_dataset"))
    parser.add_argument("--output", type=Path, default=Path("trained_profiles"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    if not os.getenv("MODEL_MANIFEST_HMAC_KEY"):
        raise RuntimeError("MODEL_MANIFEST_HMAC_KEY is required")

    participants = discover_dataset(args.dataset)
    if not participants:
        raise ValueError("No preprocessed participant/session directories found")

    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output / ".feature_cache"
    jobs = [
        (participant_id, session_dir, cache_dir / participant_id)
        for participant_id, session_dirs in participants.items()
        for session_dir in session_dirs
    ]

    session_payloads = {participant_id: [] for participant_id in participants}
    feature_names = set()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as executor:
        futures = [executor.submit(cache_session, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            participant_id, session_name, payload = future.result()
            session_payloads[participant_id].append((session_name, payload))
            feature_names.update(payload.keys())
            if index % 100 == 0 or index == len(futures):
                print(f"Extracted {index}/{len(futures)} sessions", flush=True)

    for participant_id in session_payloads:
        session_payloads[participant_id].sort(
            key=lambda item: session_sort_key(args.dataset / participant_id / item[0])
        )

    feature_names = sorted(feature_names)
    comparison = []
    trained_count = 0
    skipped_count = 0
    for index, participant_id in enumerate(sorted(participants), start=1):
        payloads = session_payloads[participant_id]
        metadata, status = train_profile(
            participant_id,
            payloads,
            session_payloads,
            feature_names,
            args.output,
            comparison,
        )
        if metadata:
            trained_count += 1
        else:
            skipped_count += 1
        print(f"[{index}/{len(participants)}] {status}", flush=True)

    manifest = {
        "methodology": "earlier_sessions_training_later_sessions_validation",
        "participant_count": len(participants),
        "trained_participant_count": trained_count,
        "skipped_participant_count": skipped_count,
        "feature_names": feature_names,
        "minimum_training_sessions": MIN_TRAINING_SESSIONS,
        "raw_files_used": 0,
        "profiles": comparison,
    }
    atomic_write_json(args.output / "profiles.json", manifest, envelope=True)
    print(
        f"Training complete: {trained_count} trained, {skipped_count} skipped. "
        f"Manifest: {args.output / 'profiles.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
