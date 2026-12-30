import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from app import DB, USER_MODELS_DIR
from app import user_model_path


def purge_expired_data(retention_days, database=DB, models_dir=USER_MODELS_DIR):
    if (
        isinstance(retention_days, bool)
        or not isinstance(retention_days, int)
        or retention_days < 1
    ):
        raise ValueError("retention_days must be a positive integer")
    database = Path(database)
    models_dir = Path(models_dir)
    with closing(sqlite3.connect(database)) as connection, connection:
        affected_users = [
            row[0]
            for row in connection.execute(
                """
                SELECT DISTINCT user_id
                FROM feature_samples
                WHERE user_id IS NOT NULL
                  AND created_at < datetime('now', ?)
                """,
                (f"-{retention_days} days",),
            )
        ]
        deleted = connection.execute(
            "DELETE FROM feature_samples WHERE created_at < datetime('now', ?)",
            (f"-{retention_days} days",),
        ).rowcount
        connection.commit()

    removed_models = 0
    for user_id in affected_users:
        path = user_model_path(user_id)
        if path.parent.resolve() != models_dir.resolve():
            path = models_dir / path.name
        if path.exists():
            path.unlink()
            removed_models += 1
    return {"deleted_samples": deleted, "invalidated_models": removed_models}


def main():
    parser = argparse.ArgumentParser(
        description="Delete expired behavioral features and invalidate affected profiles."
    )
    configured_days = os.getenv("BEHAVIORAL_DATA_RETENTION_DAYS")
    parser.add_argument(
        "--retention-days",
        type=int,
        default=int(configured_days) if configured_days else None,
    )
    parser.add_argument("--database", type=Path, default=DB)
    parser.add_argument("--models-dir", type=Path, default=USER_MODELS_DIR)
    args = parser.parse_args()
    if args.retention_days is None:
        parser.error("--retention-days or BEHAVIORAL_DATA_RETENTION_DAYS is required")
    result = purge_expired_data(
        args.retention_days,
        database=args.database,
        models_dir=args.models_dir,
    )
    print(
        f"Deleted {result['deleted_samples']} samples and invalidated "
        f"{result['invalidated_models']} user models."
    )


if __name__ == "__main__":
    main()
