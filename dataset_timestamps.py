import csv
from bisect import bisect_left

import numpy as np


def _timestamp(row):
    for key in ("timestamp", "timestamp_ms", "TimeStamp", "relative_time_ms"):
        if key in row:
            try:
                return float(row[key])
            except (TypeError, ValueError):
                return None
    return None


def read_timestamped_csv(path, required_axes=("x", "y", "z")):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        timestamp_columns = {
            "timestamp", "timestamp_ms", "TimeStamp", "relative_time_ms"
        }
        has_timestamp_column = bool(
            set(reader.fieldnames or ()) & timestamp_columns
        )
        for row_index, row in enumerate(reader):
            timestamp = _timestamp(row)
            if timestamp is None:
                if has_timestamp_column:
                    raise ValueError(f"Invalid timestamp in {path} at row {row_index + 2}")
                timestamp = float(row_index)
            try:
                vector = np.array([float(row[axis]) for axis in required_axes], dtype=float)
            except (KeyError, TypeError, ValueError):
                continue
            if timestamp is None or not np.isfinite(vector).all() or not np.isfinite(timestamp):
                continue
            if rows and timestamp <= rows[-1][0]:
                raise ValueError(f"Timestamps must be strictly increasing in {path}")
            rows.append((timestamp, vector))
    return rows


def align_two_streams(accel_rows, gyro_rows, max_jitter_ms=50.0):
    gyro_times = np.array([timestamp for timestamp, _ in gyro_rows], dtype=float)
    aligned_accel = []
    aligned_gyro = []
    for accel_time, accel in accel_rows:
        position = bisect_left(gyro_times, accel_time)
        candidates = []
        if position < len(gyro_times):
            candidates.append(position)
        if position:
            candidates.append(position - 1)
        if not candidates:
            continue
        nearest = min(candidates, key=lambda index: abs(gyro_times[index] - accel_time))
        if abs(gyro_times[nearest] - accel_time) <= max_jitter_ms:
            aligned_accel.append(accel)
            aligned_gyro.append(gyro_rows[nearest][1])
    return np.asarray(aligned_accel, dtype=float), np.asarray(aligned_gyro, dtype=float)
