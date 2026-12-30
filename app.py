from flask import Flask, jsonify, render_template, request, session
from werkzeug.exceptions import HTTPException
import hashlib
import json
import os
import numpy as np
import sqlite3
from contextlib import closing
from pathlib import Path
import re
from typing import Any, cast
from dotenv import load_dotenv
from marshmallow import ValidationError
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from behavioral_model import BehavioralAutoencoder
from feature_pipeline import (
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_sensor_window_features,
)
from security import require_auth
from validation import AnalyzeSchema, EnrollmentSchema
from model_store import atomic_write_json, read_verified_json, ManifestIntegrityError
from profile_transaction import enrollment_transaction

load_dotenv()

app = Flask(__name__)
app_environment = os.getenv("FLASK_ENV", "development")
app.config.update(
    SECRET_KEY=(
        os.getenv("SESSION_SECRET_KEY")
        if app_environment == "production"
        else os.urandom(32)
    ),
    SESSION_COOKIE_SECURE=app_environment == "production",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Strict",
    MAX_CONTENT_LENGTH=int(os.getenv("MAX_REQUEST_BYTES", "1048576")),
)
if app_environment == "production":
    ratelimit_storage_uri = os.getenv("RATELIMIT_STORAGE_URL", "memory://")
else:
    ratelimit_storage_uri = "memory://"

limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["300 per hour"],
    storage_uri=ratelimit_storage_uri,
)

BASE = Path(__file__).resolve().parent
DB = BASE / "behavioral_profile.db"
USER_MODELS_DIR = BASE / "user_profiles"
DATASET_MODELS_DIR = BASE / "trained_models"
DATASET_PROFILES_FILE = DATASET_MODELS_DIR / "profiles.json"
DATASET_MODEL_CACHE = {}
MIN_ENROLLMENT_SAMPLES = 20
MIN_PROFILE_SAMPLES = 25

def init_db():
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS feature_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                device_id TEXT,
                feature_schema_version TEXT,
                features_json TEXT,
                window_size INTEGER,
                swipe_velocity REAL,
                tap_pressure REAL,
                stroke_curvature REAL,
                hold_time REAL,
                orientation_micro_dynamics REAL,
                label TEXT DEFAULT 'legitimate',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        columns = {
            row[1] for row in con.execute("PRAGMA table_info(feature_samples)")
        }
        additions = {
            "user_id": "TEXT",
            "device_id": "TEXT",
            "feature_schema_version": "TEXT",
            "features_json": "TEXT",
            "window_size": "INTEGER",
        }
        for column, sql_type in additions.items():
            if column not in columns:
                con.execute(
                    f"ALTER TABLE feature_samples ADD COLUMN {column} {sql_type}"
                )
        con.execute(
            "CREATE INDEX IF NOT EXISTS feature_samples_user_created "
            "ON feature_samples(user_id, created_at)"
        )

init_db()

@app.errorhandler(HTTPException)
def handle_http_error(error):
    return jsonify({
        "ok": False,
        "error": error.name,
        "message": error.description,
    }), error.code

@app.errorhandler(Exception)
def handle_unexpected_error(error):
    app.logger.exception("Unhandled API error")
    return jsonify({"ok": False, "error": "Internal server error"}), 500


@app.get("/health/live")
def liveness():
    return jsonify({"ok": True})


@app.get("/health/ready")
def readiness():
    try:
        with closing(sqlite3.connect(DB)) as connection, connection:
            connection.execute("SELECT 1").fetchone()
    except sqlite3.Error:
        app.logger.exception("Readiness database check failed")
        return jsonify({"ok": False, "error": "Database is not ready"}), 503
    return jsonify({"ok": True})


def legitimate_samples(n=400, seed=None):
    rng = np.random.default_rng(seed)
    mean = np.array([1.20, 0.56, 0.31, 0.42, 0.18])
    std  = np.array([0.16, 0.07, 0.08, 0.09, 0.05])
    x = rng.normal(mean, std, size=(n, 5))
    return np.clip(x, 0.001, None)

def user_model_path(user_id):
    if not isinstance(user_id, str) or not user_id:
        raise ValueError("A verified user ID is required")
    filename = hashlib.sha256(user_id.encode("utf-8")).hexdigest() + ".json"
    return USER_MODELS_DIR / filename


def _profile_payload(model, window_size):
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "window_size": window_size,
        "model": model.to_json(),
    }


def _model_from_profile(payload):
    if (
        payload.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
        or payload.get("feature_names") != list(FEATURE_NAMES)
        or isinstance(payload.get("window_size"), bool)
        or not isinstance(payload.get("window_size"), int)
        or not 2 <= payload["window_size"] <= 100000
        or not isinstance(payload.get("model"), dict)
    ):
        raise ManifestIntegrityError("Profile feature schema is incompatible")
    return BehavioralAutoencoder.from_json(payload["model"])


def save_samples(connection, x, user_id, device_id, window_size):
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, int)
        or not 2 <= window_size <= 100000
    ):
        raise ValueError("window_size must be an integer between 2 and 100000")
    values = np.asarray(x, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Samples do not match the active feature schema")
    device_id_hash = hashlib.sha256(device_id.encode("utf-8")).hexdigest()
    connection.executemany(
        """
        INSERT INTO feature_samples
        (user_id, device_id, feature_schema_version, features_json, window_size, label)
        VALUES (?, ?, ?, ?, ?, 'legitimate')
        """,
        [
            (
                user_id,
                device_id_hash,
                FEATURE_SCHEMA_VERSION,
                json.dumps(dict(zip(FEATURE_NAMES, row.tolist())), separators=(",", ":")),
                window_size,
            )
            for row in values
        ],
    )


def load_samples(user_id, connection=None, window_size=None):
    if not isinstance(user_id, str) or not user_id:
        raise ValueError("A verified user ID is required")
    owns_connection = connection is None
    con = connection or sqlite3.connect(DB)
    try:
        rows = con.execute(
            """
            SELECT features_json
            FROM feature_samples
            WHERE user_id=? AND label='legitimate'
              AND feature_schema_version=?
              AND features_json IS NOT NULL
              AND (? IS NULL OR window_size=?)
            ORDER BY id
            """,
            (user_id, FEATURE_SCHEMA_VERSION, window_size, window_size),
        ).fetchall()
    finally:
        if owns_connection:
            con.close()

    samples = []
    for (encoded,) in rows:
        try:
            features = json.loads(encoded)
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("Stored profile feature data is invalid") from error
        if not isinstance(features, dict) or set(features) != set(FEATURE_NAMES):
            raise RuntimeError("Stored profile feature schema is invalid")
        sample = np.asarray([features[name] for name in FEATURE_NAMES], dtype=float)
        if not np.isfinite(sample).all():
            raise RuntimeError("Stored profile contains non-finite values")
        samples.append(sample)
    return np.asarray(samples, dtype=float).reshape(-1, len(FEATURE_NAMES))


def train_model(user_id, connection=None, window_size=DEFAULT_WINDOW_SIZE):
    samples = load_samples(user_id, connection, window_size)
    if len(samples) < MIN_PROFILE_SAMPLES:
        raise RuntimeError(
            f"At least {MIN_PROFILE_SAMPLES} samples are required to train and calibrate this profile"
        )
    split = max(20, int(len(samples) * 0.8))
    split = min(split, len(samples) - 1)
    model = BehavioralAutoencoder().fit(
        samples[:split],
        genuine_validation=samples[split:],
    )
    return model, len(samples)


def get_model(user_id):
    model_path = user_model_path(user_id)
    if not model_path.is_file():
        raise FileNotFoundError("No enrolled profile for this user")
    payload = read_verified_json(model_path)
    return _model_from_profile(payload), payload


def get_user_window_size(user_id, connection=None):
    owns_connection = connection is None
    con = connection or sqlite3.connect(DB)
    try:
        rows = con.execute(
            "SELECT DISTINCT window_size FROM feature_samples "
            "WHERE user_id=? AND window_size IS NOT NULL",
            (user_id,),
        ).fetchall()
    finally:
        if owns_connection:
            con.close()
    sizes = {row[0] for row in rows}
    if len(sizes) > 1:
        raise RuntimeError("Profile contains samples from incompatible feature windows")
    return next(iter(sizes), DEFAULT_WINDOW_SIZE)


def load_dataset_manifest():
    if not DATASET_PROFILES_FILE.exists():
        return {"profiles": []}
    return read_verified_json(DATASET_PROFILES_FILE)


def get_dataset_profile(user_id):
    if not isinstance(user_id, str) or not re.fullmatch(r"\d+", user_id):
        raise ValueError("A numeric participant ID is required.")
    profiles = load_dataset_manifest()["profiles"]
    profile = next(
        (item for item in profiles if item["participant_id"] == user_id),
        None,
    )
    if profile is None:
        raise FileNotFoundError(f"No trained profile for participant {user_id}.")
    if (
        profile.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
        or profile.get("feature_names") != list(FEATURE_NAMES)
        or isinstance(profile.get("window_size"), bool)
        or not isinstance(profile.get("window_size"), int)
        or not 2 <= profile["window_size"] <= 100000
    ):
        raise ManifestIntegrityError("Dataset profile feature schema is incompatible")
    return profile


def get_dataset_model(user_id):
    profile = get_dataset_profile(user_id)
    model_path = DATASET_MODELS_DIR / f"{user_id}.json"
    if not model_path.exists():
        raise FileNotFoundError("Safe signed model artifact not found")
    modified_at = model_path.stat().st_mtime
    cached = DATASET_MODEL_CACHE.get(user_id)
    if cached is not None and cached[0] == modified_at:
        return cached[1], profile

    payload = read_verified_json(model_path)
    if payload.get("window_size") != profile["window_size"]:
        raise ManifestIntegrityError("Dataset model and manifest window sizes differ")
    model = _model_from_profile(payload)
    DATASET_MODEL_CACHE[user_id] = (modified_at, model)
    return model, profile


@app.route("/")
def index():
    if app_environment == "production":
        return jsonify({"ok": False, "error": "The simulation dashboard is development-only"}), 404
    session["development_session"] = True
    return render_template("index.html")

@app.post("/api/enroll")
@limiter.limit("10 per hour")
@require_auth("enroll")
def enroll():
    try:
        payload = cast(dict[str, Any], EnrollmentSchema().load(request.get_json(force=True)))
    except ValidationError as error:
        return jsonify({"ok": False, "error": "Invalid enrollment payload", "details": error.messages}), 400

    user_id = payload["user_id"]
    claims = getattr(request, "auth_claims", {})
    if user_id != claims.get("sub") and "admin" not in claims.get("roles", []):
        return jsonify({"ok": False, "error": "Identity does not match enrollment subject"}), 403
    if app_environment == "production" and claims.get("device_id") != payload["device_id"]:
        return jsonify({"ok": False, "error": "Device identity does not match verified claims"}), 403

    rows = np.asarray(
        [
            [window["features"][name] for name in FEATURE_NAMES]
            for window in payload["windows"]
        ],
        dtype=float,
    )
    if not np.isfinite(rows).all() or np.any(np.abs(rows) > 1e6):
        return jsonify({"ok": False, "error": "Enrollment contains invalid feature values"}), 400

    model_path = user_model_path(user_id)
    sample_count = 0

    def db_write(connection):
        existing_sizes = {
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT window_size FROM feature_samples "
                "WHERE user_id=? AND window_size IS NOT NULL",
                (user_id,),
            ).fetchall()
        }
        if existing_sizes and existing_sizes != {payload["window_size"]}:
            raise ValueError(
                "Profile window size cannot change without deleting the existing profile"
            )
        save_samples(
            connection,
            rows,
            user_id,
            payload["device_id"],
            payload["window_size"],
        )

    def model_write(path, connection):
        nonlocal sample_count
        sample_count = len(
            load_samples(user_id, connection, payload["window_size"])
        )
        if sample_count >= MIN_PROFILE_SAMPLES:
            model, sample_count = train_model(
                user_id, connection, payload["window_size"]
            )
            atomic_write_json(
                path, _profile_payload(model, payload["window_size"])
            )

    try:
        with enrollment_transaction(DB, model_path, db_write, model_write):
            pass
    except ValueError as error:
        return jsonify({"ok": False, "error": str(error)}), 409
    return jsonify({
        "ok": True,
        "message": "Verified-user behavioral profile enrolled.",
        "samples_in_profile": sample_count,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "features": list(FEATURE_NAMES),
    })

@app.post("/api/analyze")
@limiter.limit("60 per minute")
@require_auth("analyze")
def analyze():
    try:
        payload = cast(dict[str, Any], AnalyzeSchema().load(request.get_json(force=True)))
    except ValidationError as error:
        return jsonify({"ok": False, "error": "Invalid analysis payload", "details": error.messages}), 400
    features = payload.get("features")

    if features is None:
        try:
            features = extract_sensor_window_features(
                payload.get("accelerometer"),
                payload.get("gyroscope"),
                expected_window_size=payload["window_size"],
            )
        except (TypeError, ValueError) as error:
            return jsonify({"ok": False, "error": str(error)}), 400

    try:
        x = np.asarray([features[name] for name in FEATURE_NAMES], dtype=float).reshape(1, -1)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Features must match the active schema"}), 400
    if not np.isfinite(x).all() or np.any(np.abs(x) > 1e6):
        return jsonify({"ok": False, "error": "Features contain invalid values"}), 400

    claims = getattr(request, "auth_claims", {})
    subject = claims.get("sub")
    requested_user_id = payload.get("user_id", subject)
    if not isinstance(requested_user_id, str) or not requested_user_id:
        return jsonify({"ok": False, "error": "Authenticated subject is required"}), 401
    public_demo_profile = app_environment != "production" and requested_user_id.isdigit()
    if (
        requested_user_id != subject
        and "admin" not in claims.get("roles", [])
        and not public_demo_profile
    ):
        return jsonify({"ok": False, "error": "Cannot access another user's profile"}), 403

    if public_demo_profile:
        try:
            model, profile = get_dataset_model(requested_user_id)
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"ok": False, "error": str(error)}), 404
        feature_names = profile["feature_names"]
        if payload["window_size"] != profile["window_size"]:
            return jsonify({"ok": False, "error": "Feature window size does not match the trained profile"}), 400
    else:
        try:
            model, profile = get_model(requested_user_id)
        except FileNotFoundError:
            return jsonify({"ok": False, "error": "No enrolled profile for this user"}), 404
        if payload["window_size"] != profile["window_size"]:
            return jsonify({"ok": False, "error": "Feature window size does not match the trained profile"}), 400
        feature_names = list(FEATURE_NAMES)

    prediction = int(model.predict(x)[0])     # 1 legitimate, -1 anomaly
    raw_score = float(model.decision_function(x)[0])

    anomaly_score = float(model.anomaly_scores(x)[0])
    threshold = model.score_threshold
    impostor = prediction == -1 or anomaly_score > threshold

    return jsonify({
        "ok": True,
        "features": dict(zip(feature_names, map(float, x[0]))),
        "raw_model_score": raw_score,
        "anomaly_score": round(anomaly_score, 2),
        "threshold": threshold,
        "window_size": profile["window_size"],
        "decision": "IMPOSTOR DETECTED" if impostor else "LEGITIMATE USER",
        "access": not impostor
    })

@app.post("/api/update-model")
@limiter.limit("5 per hour")
@require_auth("admin")
def update_model():
    claims = getattr(request, "auth_claims", {})
    user_id = request.args.get("user_id", claims.get("sub"))
    if user_id != claims.get("sub") and "admin" not in claims.get("roles", []):
        return jsonify({"ok": False, "error": "Cannot update another user's profile"}), 403
    try:
        window_size = get_user_window_size(user_id)
        model, count = train_model(user_id, window_size=window_size)
    except RuntimeError as error:
        return jsonify({"ok": False, "error": str(error)}), 409
    atomic_write_json(
        user_model_path(user_id), _profile_payload(model, window_size)
    )
    return jsonify({
        "ok": True,
        "message": "Periodic model update completed.",
        "samples_in_profile": count
    })

@app.get("/api/profile")
@require_auth("analyze")
def profile():
    claims = getattr(request, "auth_claims", {})
    user_id = request.args.get("user_id", claims.get("sub"))
    public_demo_profile = app_environment != "production" and user_id.isdigit()
    if (
        user_id != claims.get("sub")
        and "admin" not in claims.get("roles", [])
        and not public_demo_profile
    ):
        return jsonify({"ok": False, "error": "Cannot access another user's profile"}), 403

    if app_environment != "production" and user_id == "development-browser":
        manifest = load_dataset_manifest()
        return jsonify({
            "ok": True,
            "profiles": [
                {
                    "participant_id": item["participant_id"],
                    "window_size": item["window_size"],
                }
                for item in manifest["profiles"]
                if item.get("feature_schema_version") == FEATURE_SCHEMA_VERSION
            ],
        })

    if public_demo_profile:
        try:
            model, dataset_profile = get_dataset_model(user_id)
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"ok": False, "error": str(error)}), 404
        return jsonify({
            "ok": True,
            "participant_id": user_id,
            "threshold": round(model.score_threshold, 2),
            "window_size": dataset_profile["window_size"],
        })

    model_path = user_model_path(user_id)
    model_ready = model_path.is_file()
    profile_payload = None
    if model_ready:
        profile_payload = read_verified_json(model_path)
        _model_from_profile(profile_payload)
    window_size = (
        profile_payload["window_size"]
        if profile_payload is not None
        else get_user_window_size(user_id)
    )
    return jsonify({
        "ok": True,
        "samples_in_profile": int(len(load_samples(user_id, window_size=window_size))),
        "model_ready": model_ready,
        "model": "Shrinkage-Mahalanobis behavioral profile",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "window_size": window_size,
    })


@app.delete("/api/profile")
@require_auth("analyze")
def delete_profile():
    claims = getattr(request, "auth_claims", {})
    user_id = claims.get("sub")
    model_path = user_model_path(user_id)
    with closing(sqlite3.connect(DB)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM feature_samples WHERE user_id=?", (user_id,))
        connection.commit()
    try:
        model_path.unlink(missing_ok=True)
    except OSError:
        app.logger.exception("Could not remove profile model for authenticated user")
        return jsonify({"ok": False, "error": "Profile data was deleted but model cleanup failed"}), 500
    return jsonify({"ok": True, "message": "Profile samples and model deleted"})


if __name__ == "__main__":
    init_db()
    if os.getenv("FLASK_ENV") == "production":
        raise RuntimeError("Use Gunicorn or Waitress instead of the Flask development server")
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost", "::1"}:
        if os.getenv("ALLOW_EXTERNAL_BIND") != "1":
            raise RuntimeError(
                "External development binds require ALLOW_EXTERNAL_BIND=1"
            )
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(debug=False, host=host, port=port)
