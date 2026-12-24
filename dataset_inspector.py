import csv
import json
import os
import re
import argparse
from collections import Counter
from pathlib import Path


ALLOWED_FILES = (
    "Accelerometer.csv",
    "Activity.csv",
    "Gyroscope.csv",
    "KeyPressEvent.csv",
    "Magnetometer.csv",
    "OneFingerTouchEvent.csv",
    "PinchEvent.csv",
    "ScrollEvent.csv",
    "StrokeEvent.csv",
)


def inspect_dataset(dataset_dir, output_report="dataset_inspection_report.json"):
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(dataset_dir)

    participants = sorted(
        path for path in dataset_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"\d+", path.name)
    )
    session_dirs = set()
    missing = Counter()
    empty = Counter()
    corrupted = Counter()
    invalid_headers = Counter()
    usable_files = Counter()
    schemas = {}
    duplicate_paths = set()
    inspected_paths = set()

    for participant in participants:
        for dirpath, _, filenames in os.walk(participant):
            preprocessed = Path(dirpath)
            if preprocessed.name != "preprocessed":
                continue

            session_dirs.add(preprocessed.parent.resolve())
            for filename in ALLOWED_FILES:
                path = preprocessed / filename
                if not path.is_file():
                    missing[filename] += 1
                    continue

                resolved = path.resolve()
                if resolved in inspected_paths:
                    continue
                inspected_paths.add(resolved)

                if path.stat().st_size == 0:
                    empty[filename] += 1
                    continue

                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as source:
                        reader = csv.reader(source)
                        header = next(reader, None)
                        if not header or all(not value.strip() for value in header):
                            invalid_headers[filename] += 1
                            continue
                        first_row = next(reader, None)
                        has_data = first_row is not None
                    usable_files[filename] += 1 if has_data else 0
                    if not has_data:
                        empty[filename] += 1
                    key = tuple(value.strip() for value in header)
                    schemas.setdefault(filename, Counter())[key] += 1
                except Exception as exc:
                    corrupted[filename] += 1

    report = {
        "dataset_root": str(dataset_dir.resolve()),
        "allowed_modalities": list(ALLOWED_FILES),
        "participant_count": len(participants),
        "session_count": len(session_dirs),
        "preprocessed_file_count": len(inspected_paths),
        "usable_file_counts": dict(sorted(usable_files.items())),
        "missing_file_counts": dict(sorted(missing.items())),
        "empty_file_counts": dict(sorted(empty.items())),
        "corrupted_file_counts": dict(sorted(corrupted.items())),
        "invalid_header_counts": dict(sorted(invalid_headers.items())),
        "schemas": {
            filename: [
                {"columns": list(header), "file_count": count}
                for header, count in counts.items()
            ]
            for filename, counts in schemas.items()
        },
        "duplicate_paths_detected": len(duplicate_paths),
        "raw_files_used": 0,
    }
    output_path = Path(output_report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Inspect a preprocessed behavioral dataset")
    parser.add_argument("--dataset", default="public_dataset")
    parser.add_argument("--report", default="dataset_inspection_report.json")
    args = parser.parse_args()
    report = inspect_dataset(args.dataset, args.report)
    print(json.dumps({
        "participant_count": report["participant_count"],
        "session_count": report["session_count"],
        "preprocessed_file_count": report["preprocessed_file_count"],
        "usable_file_counts": report["usable_file_counts"],
        "missing_file_counts": report["missing_file_counts"],
        "empty_file_counts": report["empty_file_counts"],
        "corrupted_file_counts": report["corrupted_file_counts"],
        "report": str(Path(args.report).resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
