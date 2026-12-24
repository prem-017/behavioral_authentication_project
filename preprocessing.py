import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd


ALLOWED_MODALITIES = {
    "Accelerometer.csv",
    "Activity.csv",
    "Gyroscope.csv",
    "KeyPressEvent.csv",
    "Magnetometer.csv",
    "OneFingerTouchEvent.csv",
    "PinchEvent.csv",
    "ScrollEvent.csv",
    "StrokeEvent.csv",
}


def read_preprocessed_csv(path, max_rows=None):
    path = Path(path)
    if path.parent.name != "preprocessed":
        raise ValueError(f"Raw CSV rejected; expected a preprocessed path: {path}")
    if path.name not in ALLOWED_MODALITIES:
        raise ValueError(f"Unsupported modality: {path.name}")
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()

    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, nrows=max_rows)
    if len(frame.columns) == 1 and str(frame.columns[0]).lower().strip().startswith("column"):
        return pd.DataFrame()

    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.drop_duplicates()
    return frame


def numeric_columns(frame):
    return [
        column for column in frame.select_dtypes(include=[np.number]).columns
        if not str(column).lower().startswith(("column", "label"))
    ]


def find_timestamp_column(frame):
    candidates = ("timestamp", "timestamp_ms", "start_time", "device_time")
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def timestamp_seconds(series):
    values = pd.to_numeric(series, errors="coerce").astype(float)
    median = values.dropna().median()
    scale = 1000.0 if median is not None and abs(median) > 1e11 else 1.0
    return values / scale


def synchronize_streams(frames, tolerance_seconds=0.05):
    indexed = []
    for modality, frame in frames.items():
        timestamp_column = find_timestamp_column(frame)
        if timestamp_column is None or frame.empty:
            continue
        copy = frame.copy()
        copy["_timestamp_seconds"] = timestamp_seconds(copy[timestamp_column])
        copy = copy.dropna(subset=["_timestamp_seconds"]).sort_values("_timestamp_seconds")
        indexed.append((modality, copy))
    return indexed

