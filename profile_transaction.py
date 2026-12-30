import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def enrollment_transaction(db_path, model_path, db_write, model_write):
    """Coordinates SQLite commit and model replacement with rollback where possible."""
    db_path = Path(db_path)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    backup_fd, backup_name = tempfile.mkstemp(prefix="model-backup-", dir=model_path.parent)
    os.close(backup_fd)
    backup_path = Path(backup_name)

    if model_path.exists():
        backup_path.write_bytes(model_path.read_bytes())
    else:
        backup_path.unlink()

    connection = sqlite3.connect(db_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        db_write(connection)
        model_write(model_path, connection)
        connection.commit()
        yield
    except Exception:
        connection.rollback()
        if backup_path.exists():
            backup_path.replace(model_path)
        elif model_path.exists():
            model_path.unlink()
        raise
    finally:
        connection.close()
        backup_path.unlink(missing_ok=True)
