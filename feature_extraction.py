from feature_pipeline import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STRIDE,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_session_windows,
    extract_sliding_windows,
    extract_window_features,
)


def extract_session_features(
    preprocessed_dir,
    window_size=DEFAULT_WINDOW_SIZE,
    stride=DEFAULT_WINDOW_STRIDE,
):
    """Compatibility entry point returning one canonical feature row per window."""
    return extract_session_windows(
        preprocessed_dir,
        window_size=window_size,
        stride=stride,
    )
