import numpy as np
import pandas as pd

from preprocessing import numeric_columns, read_preprocessed_csv


MOTION_FILES = (
    "Accelerometer.csv",
    "Gyroscope.csv",
    "Magnetometer.csv",
)
EVENT_FILES = (
    "OneFingerTouchEvent.csv",
    "PinchEvent.csv",
    "ScrollEvent.csv",
    "StrokeEvent.csv",
    "KeyPressEvent.csv",
)


def vector_statistics(values, prefix):
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        return {}
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_var": float(np.var(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_rms": float(np.sqrt(np.mean(np.square(values)))),
        f"{prefix}_energy": float(np.mean(np.square(values))),
    }


def motion_features(frame, modality):
    if frame.empty:
        return {}
    features = {}
    named_axes = [column for column in ("x", "y", "z") if column in frame.columns]
    for axis in named_axes:
        values = pd.to_numeric(frame[axis], errors="coerce").to_numpy(dtype=float)
        features.update(vector_statistics(values, f"{modality.lower()}_{axis}"))

    numeric = frame[named_axes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    numeric = numeric[np.isfinite(numeric).all(axis=1)]
    if len(numeric):
        magnitude = np.linalg.norm(numeric, axis=1)
        features.update(vector_statistics(magnitude, f"{modality.lower()}_magnitude"))
        jerk = np.diff(magnitude)
        if len(jerk):
            features.update(vector_statistics(jerk, f"{modality.lower()}_jerk"))
    return features


def event_features(frame, modality):
    if frame.empty:
        return {}
    features = {}
    numeric = [column for column in numeric_columns(frame) if column in frame.columns]
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        features.update(vector_statistics(values, f"{modality.lower()}_{column.lower()}"))

    timestamp_column = next(
        (column for column in ("timestamp", "timestamp_ms", "device_time") if column in frame.columns),
        None,
    )
    if timestamp_column is not None and len(frame):
        timestamps = pd.to_numeric(frame[timestamp_column], errors="coerce").to_numpy(dtype=float)
        timestamps = timestamps[np.isfinite(timestamps)]
        if len(timestamps):
            median = np.median(timestamps)
            scale = 1000.0 if abs(median) > 1e11 else 1.0
            seconds = timestamps / scale
            duration = float(np.max(seconds) - np.min(seconds))
            intervals = np.diff(np.sort(seconds))
            features[f"{modality.lower()}_duration"] = duration
            features[f"{modality.lower()}_frequency"] = float(len(seconds) / max(duration, 1e-9))
            if len(intervals):
                features.update(vector_statistics(intervals, f"{modality.lower()}_interval"))

    coordinate_columns = [column for column in ("x", "y") if column in frame.columns]
    if len(coordinate_columns) == 2:
        coordinates = frame[coordinate_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
        if len(coordinates) >= 2:
            distance = np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
            features.update(vector_statistics(distance, f"{modality.lower()}_distance"))
            if timestamp_column:
                timestamps = pd.to_numeric(frame[timestamp_column], errors="coerce").to_numpy(dtype=float)
                timestamps = timestamps[np.isfinite(timestamps)]
                if len(timestamps) == len(coordinates):
                    seconds = timestamps / (1000.0 if abs(np.median(timestamps)) > 1e11 else 1.0)
                    speed = distance / np.maximum(np.diff(seconds), 1e-9)
                    features.update(vector_statistics(speed, f"{modality.lower()}_speed"))
    return features


def activity_features(frame):
    if frame.empty:
        return {}
    features = {}
    for column in ("start_time", "end_time", "start_time_ns", "end_time_ns"):
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            features.update(vector_statistics(values, f"activity_{column.lower()}"))
    if "start_time" in frame.columns and "end_time" in frame.columns:
        start = pd.to_numeric(frame["start_time"], errors="coerce").to_numpy(dtype=float)
        end = pd.to_numeric(frame["end_time"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(start) & np.isfinite(end) & (end >= start)
        durations = (end[valid] - start[valid])
        features.update(vector_statistics(durations, "activity_duration"))
        if len(durations):
            features["activity_frequency"] = float(len(durations) / max(np.sum(durations), 1e-9))
    if "activity_type" in frame.columns:
        distribution = frame["activity_type"].fillna("unknown").astype(str).value_counts(normalize=True)
        for activity, ratio in distribution.items():
            features[f"activity_distribution_{activity}"] = float(ratio)
    return features


def extract_session_features(preprocessed_dir):
    preprocessed_dir = str(preprocessed_dir)
    from pathlib import Path

    preprocessed_dir = Path(preprocessed_dir)
    if preprocessed_dir.name != "preprocessed":
        raise ValueError(f"Raw session folder rejected: {preprocessed_dir}")

    features = {}
    for filename in (MOTION_FILES + EVENT_FILES + ("Activity.csv",)):
        frame = read_preprocessed_csv(preprocessed_dir / filename)
        if frame.empty:
            continue
        modality = filename[:-4]
        if filename in MOTION_FILES:
            features.update(motion_features(frame, modality))
        elif filename == "Activity.csv":
            features.update(activity_features(frame))
        else:
            features.update(event_features(frame, modality))
    return features
