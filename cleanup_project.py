from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path


PROTECTED_DIRECTORY_ROOTS = {
    ".git",
    ".github",
    "public_dataset",
    ".venv",
    "venv",
}

PROTECTED_DIRECTORIES = PROTECTED_DIRECTORY_ROOTS | {"trained_models", "trained_profiles"}

PROTECTED_SOURCE_FILES = {
    "app.py",
    "behavioral_features.py",
    "behavioral_model.py",
    "behavioral_profile.db",
    "dataset_inspection_report.json",
    "dataset_inspector.py",
    "dataset_timestamps.py",
    "drift.py",
    "evaluation.py",
    "feature_extraction.py",
    "inference.py",
    "model.json",
    "model.pkl",
    "model_store.py",
    "preprocessing.py",
    "profile_transaction.py",
    "README.md",
    "requirements.txt",
    "security.py",
    "train.py",
    "train_public_dataset.py",
    "validation.py",
}


class CleanupResult:
    def __init__(self) -> None:
        self.deleted_files = 0
        self.deleted_directories = 0
        self.deleted_bytes = 0
        self.errors: list[str] = []


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} PiB"


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root)
        return True
    except (ValueError, RuntimeError):
        return False


def safe_size(path: Path) -> int:
    try:
        if path.is_file() or path.is_symlink():
            return path.lstat().st_size
        return sum(
            child.lstat().st_size
            for child in path.rglob("*")
            if child.is_file() and not child.is_symlink()
        )
    except OSError:
        return 0


def remove_file(path: Path, root: Path, dry_run: bool, result: CleanupResult) -> None:
    if not is_within(path, root):
        result.errors.append(f"Skipped path outside workspace: {path}")
        return
    if path.name in PROTECTED_SOURCE_FILES:
        result.errors.append(f"Skipped protected source/config file: {path}")
        return

    size = safe_size(path)
    if dry_run:
        print(f"[DRY-RUN] Would delete file: {path}")
        result.deleted_files += 1
        result.deleted_bytes += size
        return

    try:
        path.unlink()
        print(f"Deleted file: {path}")
        result.deleted_files += 1
        result.deleted_bytes += size
    except FileNotFoundError:
        pass
    except PermissionError as error:
        result.errors.append(f"Permission denied: {path}: {error}")
    except OSError as error:
        result.errors.append(f"Could not delete file {path}: {error}")


def remove_directory(path: Path, root: Path, dry_run: bool, result: CleanupResult) -> None:
    if not is_within(path, root):
        result.errors.append(f"Skipped directory outside workspace: {path}")
        return
    if path.name in PROTECTED_DIRECTORIES:
        result.errors.append(f"Skipped protected directory: {path}")
        return

    size = safe_size(path)
    if dry_run:
        print(f"[DRY-RUN] Would delete directory: {path}")
        result.deleted_directories += 1
        result.deleted_bytes += size
        return

    try:
        shutil.rmtree(path)
        print(f"Deleted directory: {path}")
        result.deleted_directories += 1
        result.deleted_bytes += size
    except FileNotFoundError:
        pass
    except PermissionError as error:
        result.errors.append(f"Permission denied: {path}: {error}")
    except OSError as error:
        result.errors.append(f"Could not delete directory {path}: {error}")


def is_stale(path: Path, cutoff_seconds: float) -> bool:
    try:
        return path.stat().st_mtime < cutoff_seconds
    except OSError as error:
        raise RuntimeError(str(error)) from error


def cleanup_temporaries(root: Path, cutoff_seconds: float, dry_run: bool, result: CleanupResult) -> None:
    for path in sorted(root.rglob("*")):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue

        if relative.parts and relative.parts[0] in PROTECTED_DIRECTORY_ROOTS:
            continue
        if ".feature_cache" in relative.parts:
            continue
        if path.is_symlink():
            continue
        if path.is_file() and (
            path.suffix == ".tmp"
            or path.name.endswith(".tmp.npz")
            or path.suffix == ".temp"
        ):
            try:
                stale = is_stale(path, cutoff_seconds)
            except RuntimeError as error:
                result.errors.append(f"Could not inspect {path}: {error}")
                continue
            if stale:
                remove_file(path, root, dry_run, result)


def cleanup_feature_caches(
    root: Path,
    age_days: int,
    clear: bool,
    dry_run: bool,
    result: CleanupResult,
) -> None:
    cutoff_seconds = time.time() - age_days * 86400
    for cache in sorted(root.rglob(".feature_cache")):
        if cache.is_symlink() or not cache.is_dir() or not is_within(cache, root):
            continue
        relative = cache.relative_to(root)
        if relative.parts and relative.parts[0] in PROTECTED_DIRECTORY_ROOTS:
            continue

        if clear:
            remove_directory(cache, root, dry_run, result)
            continue

        for path in sorted(cache.rglob("*")):
            if path.is_symlink() or path.is_dir() or not path.is_file():
                continue
            try:
                stale = is_stale(path, cutoff_seconds)
            except RuntimeError as error:
                result.errors.append(f"Could not inspect {path}: {error}")
                continue
            if stale:
                remove_file(path, root, dry_run, result)

        if not dry_run:
            for directory in sorted(cache.rglob("*"), reverse=True):
                if directory.is_dir():
                    try:
                        directory.rmdir()
                    except OSError:
                        pass


def cleanup_python_caches(root: Path, age_days: int, dry_run: bool, result: CleanupResult) -> None:
    cutoff_seconds = time.time() - age_days * 86400
    for cache in sorted(root.rglob("__pycache__")):
        relative = cache.relative_to(root)
        if relative.parts and relative.parts[0] in PROTECTED_DIRECTORY_ROOTS:
            continue
        if cache.is_symlink() or not cache.is_dir() or not is_within(cache, root):
            continue

        for path in sorted(cache.rglob("*")):
            if path.is_file() and path.suffix == ".pyc":
                try:
                    stale = is_stale(path, cutoff_seconds)
                except RuntimeError as error:
                    result.errors.append(f"Could not inspect {path}: {error}")
                    continue
                if stale:
                    remove_file(path, root, dry_run, result)

        if not dry_run and cache.exists():
            try:
                cache.rmdir()
            except OSError:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely remove stale temporary files and project feature caches."
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--age-days",
        type=int,
        default=7,
        help="Delete matching files older than this many days (default: 7).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview deletions without changing files.")
    parser.add_argument(
        "--clear-feature-caches",
        action="store_true",
        help="Delete complete .feature_cache directories instead of only stale files.",
    )
    parser.add_argument("--python-caches", action="store_true", help="Remove stale __pycache__ and .pyc files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.age_days < 0:
        print("Error: --age-days must be zero or greater.", file=sys.stderr)
        return 2

    root = args.root.resolve(strict=False)
    if not root.is_dir():
        print(f"Error: workspace directory does not exist: {root}", file=sys.stderr)
        return 2

    cutoff_seconds = time.time() - args.age_days * 86400
    result = CleanupResult()

    print(f"{'[DRY-RUN] ' if args.dry_run else ''}Scanning workspace: {root}")
    cleanup_temporaries(root, cutoff_seconds, args.dry_run, result)
    cleanup_feature_caches(
        root,
        args.age_days,
        args.clear_feature_caches,
        args.dry_run,
        result,
    )
    if args.python_caches:
        cleanup_python_caches(root, args.age_days, args.dry_run, result)

    print("-" * 72)
    print(f"Files: {result.deleted_files}")
    print(f"Directories: {result.deleted_directories}")
    print(
        f"Space {'would be freed' if args.dry_run else 'freed'}: "
        f"{format_bytes(result.deleted_bytes)}"
    )
    print(f"Errors: {len(result.errors)}")
    for error in result.errors:
        print(f"  - {error}", file=sys.stderr)

    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
