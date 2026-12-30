from pathlib import Path

import numpy as np

from dataset_timestamps import align_two_streams, read_timestamped_csv


FEATURE_SCHEMA_VERSION = "motion-window-v1"
FEATURE_NAMES = (
    "accel_magnitude_mean",
    "accel_magnitude_std",
    "gyro_magnitude_mean",
    "gyro_magnitude_std",
    "accel_jerk_rms",
    "accelerometer_missing",
    "gyroscope_missing",
)
DEFAULT_WINDOW_SIZE = 256
DEFAULT_WINDOW_STRIDE = 128


def _sensor_matrix(values, name):
    if values is None:
        return None
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 3:
        raise ValueError(f"{name} must be an Nx3 numeric array")
    if len(matrix) < 2:
        raise ValueError(f"{name} must contain at least two samples")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def extract_window_features(accelerometer=None, gyroscope=None):
    accel = _sensor_matrix(accelerometer, "accelerometer")
    gyro = _sensor_matrix(gyroscope, "gyroscope")
    if accel is None and gyro is None:
        raise ValueError("At least one sensor modality is required")
    if accel is not None and gyro is not None and len(accel) != len(gyro):
        raise ValueError("Sensor streams must be timestamp-aligned")

    if accel is None:
        accel_features = (0.0, 0.0, 0.0)
    else:
        magnitude = np.linalg.norm(accel, axis=1)
        jerk = np.diff(magnitude)
        accel_features = (
            float(np.mean(magnitude)),
            float(np.std(magnitude)),
            float(np.sqrt(np.mean(np.square(jerk)))),
        )

    if gyro is None:
        gyro_features = (0.0, 0.0)
    else:
        magnitude = np.linalg.norm(gyro, axis=1)
        gyro_features = (float(np.mean(magnitude)), float(np.std(magnitude)))

    values = np.asarray(
        [
            accel_features[0],
            accel_features[1],
            gyro_features[0],
            gyro_features[1],
            accel_features[2],
            float(accel is None),
            float(gyro is None),
        ],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("Extracted features contain non-finite values")
    return dict(zip(FEATURE_NAMES, values.tolist()))


def extract_sensor_window_features(
    accelerometer=None,
    gyroscope=None,
    max_jitter_ms=50.0,
    expected_window_size=None,
):
    def rows(samples):
        if samples is None:
            return None, False
        try:
            matrix = _sensor_matrix(
                [[sample["x"], sample["y"], sample["z"]] for sample in samples],
                "sensor",
            )
        except KeyError as error:
            raise ValueError("Sensor samples require x, y, and z coordinates") from error
        has_timestamps = [
            "timestamp_ms" in sample for sample in samples
        ]
        if any(has_timestamps) and not all(has_timestamps):
            raise ValueError("Timestamps must be supplied for every sensor sample")
        timestamps = [
            float(sample["timestamp_ms"]) if has_timestamps[index] else float(index)
            for index, sample in enumerate(samples)
        ]
        if not np.isfinite(timestamps).all() or any(
            current <= previous for previous, current in zip(timestamps, timestamps[1:])
        ):
            raise ValueError("Sensor timestamps must be finite and strictly increasing")
        return list(zip(timestamps, matrix)), bool(has_timestamps and has_timestamps[0])

    accel_rows, accel_has_timestamps = rows(accelerometer)
    gyro_rows, gyro_has_timestamps = rows(gyroscope)
    if accel_rows is not None and gyro_rows is not None:
        if accel_has_timestamps != gyro_has_timestamps:
            raise ValueError("Both sensor streams must either include timestamps or omit them")
        accel, gyro = align_two_streams(
            accel_rows, gyro_rows, max_jitter_ms=max_jitter_ms
        )
        if len(accel) < 2:
            raise ValueError("Sensor streams have fewer than two aligned samples")
    else:
        accel = None if accel_rows is None else np.asarray(
            [vector for _, vector in accel_rows], dtype=float
        )
        gyro = None if gyro_rows is None else np.asarray(
            [vector for _, vector in gyro_rows], dtype=float
        )
    if accel is None and gyro is None:
        raise ValueError("At least one sensor modality is required")
    sample_count = len(accel) if accel is not None else len(gyro)
    if expected_window_size is not None and sample_count != expected_window_size:
        raise ValueError(
            f"Expected exactly {expected_window_size} samples for this feature window"
        )
    return extract_window_features(accel, gyro)


def extract_sliding_windows(
    accelerometer=None,
    gyroscope=None,
    window_size=DEFAULT_WINDOW_SIZE,
    stride=DEFAULT_WINDOW_STRIDE,
):
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 2:
        raise ValueError("window_size must be an integer of at least two")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    accel = _sensor_matrix(accelerometer, "accelerometer")
    gyro = _sensor_matrix(gyroscope, "gyroscope")
    if accel is None and gyro is None:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    if accel is not None and gyro is not None and len(accel) != len(gyro):
        raise ValueError("Sensor streams must be timestamp-aligned")

    sample_count = len(accel) if accel is not None else len(gyro)
    if sample_count < window_size:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    windows = []
    for start in range(0, sample_count - window_size + 1, stride):
        end = start + window_size
        windows.append(
            [
                extract_window_features(
                    None if accel is None else accel[start:end],
                    None if gyro is None else gyro[start:end],
                )[name]
                for name in FEATURE_NAMES
            ]
        )
    return np.asarray(windows, dtype=float)


def extract_session_windows(
    preprocessed_dir,
    window_size=DEFAULT_WINDOW_SIZE,
    stride=DEFAULT_WINDOW_STRIDE,
    max_jitter_ms=50.0,
):
    directory = Path(preprocessed_dir)
    if directory.name != "preprocessed":
        raise ValueError(f"Raw session folder rejected: {directory}")

    accel_path = directory / "Accelerometer.csv"
    gyro_path = directory / "Gyroscope.csv"
    accel_rows = read_timestamped_csv(accel_path) if accel_path.is_file() else []
    gyro_rows = read_timestamped_csv(gyro_path) if gyro_path.is_file() else []
    if not accel_rows and not gyro_rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)

    if accel_rows and gyro_rows:
        accel, gyro = align_two_streams(
            accel_rows, gyro_rows, max_jitter_ms=max_jitter_ms
        )
        if not len(accel):
            return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    elif accel_rows:
        accel = np.asarray([vector for _, vector in accel_rows], dtype=float)
        gyro = None
    else:
        accel = None
        gyro = np.asarray([vector for _, vector in gyro_rows], dtype=float)

    return extract_sliding_windows(
        accel,
        gyro,
        window_size=window_size,
        stride=stride,
    )
