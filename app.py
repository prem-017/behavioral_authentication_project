from flask import Flask, render_template, request, jsonify
from werkzeug.exceptions import HTTPException
import json
import os
import numpy as np
import sqlite3
from pathlib import Path
import re
from typing import Any, cast
from dotenv import load_dotenv
from marshmallow import ValidationError
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from behavioral_model import BehavioralAutoencoder
from security import require_auth
from validation import AnalyzeSchema, EnrollmentSchema
from model_store import atomic_write_json, read_verified_json, ManifestIntegrityError
from profile_transaction import enrollment_transaction

load_dotenv()

app = Flask(__name__)
app.config.update(
    SESSION_COOKIE_SECURE=os.getenv("FLASK_ENV") == "production",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Strict",
    MAX_CONTENT_LENGTH=int(os.getenv("MAX_REQUEST_BYTES", "1048576")),
)
app_environment = os.getenv("FLASK_ENV", "development")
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
MODEL_FILE = BASE / "model.json"
DATASET_MODELS_DIR = BASE / "trained_models"
DATASET_PROFILES_FILE = DATASET_MODELS_DIR / "profiles.json"
DATASET_MODEL_CACHE = {}

LEGACY_FEATURE_NAMES = [
    "swipe_velocity", "tap_pressure", "stroke_curvature",
    "hold_time", "orientation_micro_dynamics"
]

def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS feature_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                swipe_velocity REAL,
                tap_pressure REAL,
                stroke_curvature REAL,
                hold_time REAL,
                orientation_micro_dynamics REAL,
                label TEXT DEFAULT 'legitimate',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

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

def legitimate_samples(n=400, seed=None):
    rng = np.random.default_rng(seed)
    mean = np.array([1.20, 0.56, 0.31, 0.42, 0.18])
    std  = np.array([0.16, 0.07, 0.08, 0.09, 0.05])
    x = rng.normal(mean, std, size=(n, 5))
    return np.clip(x, 0.001, None)

def save_samples(x):
    with sqlite3.connect(DB) as con:
        con.executemany("""
            INSERT INTO feature_samples
            (swipe_velocity, tap_pressure, stroke_curvature, hold_time, orientation_micro_dynamics)
            VALUES (?, ?, ?, ?, ?)
        """, [tuple(row) for row in x])

def load_samples():
    with sqlite3.connect(DB) as con:
        rows = con.execute("""
            SELECT swipe_velocity, tap_pressure, stroke_curvature,
                   hold_time, orientation_micro_dynamics
            FROM feature_samples WHERE label='legitimate'
        """).fetchall()
    return np.array(rows, dtype=float) if rows else np.empty((0, 5))

def train_model():
    x = load_samples()
    if len(x) < 20:
        raise RuntimeError("Enrollment rejected: at least 20 genuine samples are required")

    model = BehavioralAutoencoder().fit(x)
    atomic_write_json(MODEL_FILE, model.to_json())
    return model, len(x)

def get_model():
    if MODEL_FILE.exists():
        payload = read_verified_json(MODEL_FILE)
        return BehavioralAutoencoder.from_json(payload)
    return train_model()[0]


def load_dataset_manifest():
    if not DATASET_PROFILES_FILE.exists():
        return {"profiles": []}
    try:
        return read_verified_json(DATASET_PROFILES_FILE)
    except ManifestIntegrityError:
        return {"profiles": []}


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
    model = BehavioralAutoencoder.from_json(payload)
    DATASET_MODEL_CACHE[user_id] = (modified_at, model)
    return model, profile


def preprocess(sensor_data):
    """
    Lightweight implementation of synchronization + noise filtering +
    sliding-window preparation for this web prototype.
    """
    data = np.asarray(sensor_data, dtype=float)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError("sensor_data must be an Nx3 numeric array")

    # Moving-average noise filtering.
    kernel = np.ones(3) / 3
    filtered = np.vstack([
        np.convolve(data[:, i], kernel, mode="same") for i in range(3)
    ]).T
    return filtered

def extract_features(accel, gyro, touch):
    accel = preprocess(accel)
    gyro = preprocess(gyro)

    swipe_velocity = float(np.mean(np.linalg.norm(accel[:, :2], axis=1)))
    tap_pressure = float(np.mean(touch.get("pressure", [0.55])))
    stroke_curvature = float(np.std(np.diff(accel[:, 0])) + np.std(np.diff(accel[:, 1])))
    hold_time = float(touch.get("hold_time", 0.42))
    orientation_micro_dynamics = float(np.mean(np.linalg.norm(gyro, axis=1)))

    return np.array([
        swipe_velocity,
        tap_pressure,
        stroke_curvature,
        hold_time,
        orientation_micro_dynamics
    ])

@app.route("/")
def index():
    browser_api_key = None
    if os.getenv("FLASK_ENV", "development") != "production":
        browser_api_key = os.getenv("BEHAVIORAL_API_KEY", "dev-browser-key")
    return render_template("index.html", browser_api_key=browser_api_key)

@app.post("/api/enroll")
@limiter.limit("10 per hour")
@require_auth("enroll")
def enroll():
    try:
        payload = cast(dict[str, Any], EnrollmentSchema().load(request.get_json(force=True)))
    except ValidationError as error:
        return jsonify({"ok": False, "error": "Invalid enrollment payload", "details": error.messages}), 400

    user_id = payload["user_id"]
    verified_identity = getattr(request, "auth_claims", {}).get("sub")
    if verified_identity != user_id and "admin" not in getattr(request, "auth_claims", {}).get("roles", []):
        return jsonify({"ok": False, "error": "Identity does not match enrollment subject"}), 403

    # Enrollment windows must be captured from a verified authenticated device flow.
    # Raw values are not synthetic; values are persisted only after validation above.
    rows = []
    for window in payload["windows"]:
        values = window.get("features")
        if not isinstance(values, list) or len(values) != 5:
            return jsonify({"ok": False, "error": "Each window must contain exactly five features"}), 400
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all() or np.min(values) < -1e6 or np.max(values) > 1e6:
            return jsonify({"ok": False, "error": "Enrollment window contains invalid values"}), 400
        rows.append(values)

    def db_write(connection):
        connection.executemany("""
            INSERT INTO feature_samples
            (swipe_velocity, tap_pressure, stroke_curvature, hold_time, orientation_micro_dynamics)
            VALUES (?, ?, ?, ?, ?)
        """, [tuple(row) for row in rows])

    existing = load_samples()
    training = np.vstack([existing, np.asarray(rows, dtype=float)]) if len(existing) else np.asarray(rows, dtype=float)
    model = BehavioralAutoencoder().fit(training)

    def model_write(model_path):
        atomic_write_json(model_path, model.to_json())

    with enrollment_transaction(DB, MODEL_FILE, db_write, model_write):
        pass
    count = len(training)
    return jsonify({
        "ok": True,
        "message": "Verified-user behavioral profile enrolled.",
        "samples_in_profile": count,
        "features": LEGACY_FEATURE_NAMES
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
        # Optional raw data route.
        accel = payload.get("accelerometer")
        gyro = payload.get("gyroscope")
        touch_events = payload.get("touch_events", [])
        touch: dict[str, Any] = {}
        if isinstance(touch_events, list):
            pressures = [
                event["pressure"] for event in touch_events
                if isinstance(event, dict) and isinstance(event.get("pressure"), (int, float))
            ]
            timestamps = [
                event["timestamp_ms"] for event in touch_events
                if isinstance(event, dict) and isinstance(event.get("timestamp_ms"), (int, float))
            ]
            if pressures:
                touch["pressure"] = pressures
            if len(timestamps) >= 2:
                touch["hold_time"] = max(0.0, (timestamps[-1] - timestamps[0]) / 1000.0)
        if accel is None or gyro is None:
            return jsonify({"ok": False, "error": "Provide features or accelerometer + gyroscope data."}), 400
        features = extract_features(accel, gyro, touch).tolist()

    try:
        x = np.asarray(features, dtype=float).reshape(1, -1)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Features must be numeric"}), 400
    if not np.isfinite(x).all() or np.min(x) < -1e6 or np.max(x) > 1e6:
        return jsonify({"ok": False, "error": "Features contain invalid values"}), 400
    if x.shape[1] != 5:
        return jsonify({"ok": False, "error": "Exactly 5 features are required."}), 400

    user_id = payload.get("user_id")
    if user_id is not None:
        try:
            model, profile = get_dataset_model(user_id)
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"ok": False, "error": str(error)}), 404
        feature_names = profile["feature_names"]
    else:
        model = get_model()
        feature_names = LEGACY_FEATURE_NAMES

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
        "decision": "IMPOSTOR DETECTED" if impostor else "LEGITIMATE USER",
        "access": not impostor
    })

@app.post("/api/update-model")
@limiter.limit("5 per hour")
@require_auth("admin")
def update_model():
    _, count = train_model()
    return jsonify({
        "ok": True,
        "message": "Periodic model update completed.",
        "samples_in_profile": count
    })

@app.get("/api/profile")
@require_auth("analyze")
def profile():
    manifest = load_dataset_manifest()
    user_id = request.args.get("user_id")
    if user_id is not None:
        try:
            model, _ = get_dataset_model(user_id)
        except ValueError as error:
            return jsonify({"ok": False, "error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"ok": False, "error": str(error)}), 404
        return jsonify({
            "ok": True,
            "participant_id": user_id,
            "threshold": round(model.score_threshold, 2),
        })

    return jsonify({
        "samples_in_profile": int(len(load_samples())),
        "model_ready": MODEL_FILE.exists(),
        "model": (
            "Per-participant robust Mahalanobis profiles"
            if manifest["profiles"]
            else "Neural autoencoder (one-class reconstruction anomaly detection)"
        ),
        "profiles": [
            {
                "participant_id": item["participant_id"],
                "training_windows": item["training_windows"],
                "validation_windows": item["validation_windows"],
                "genuine_acceptance_rate": item.get("genuine_acceptance_rate"),
                "impostor_acceptance_rate": item.get("impostor_acceptance_rate"),
            }
            for item in manifest["profiles"]
        ],
    })


if __name__ == "__main__":
    init_db()
    if os.getenv("FLASK_ENV") == "production":
        raise RuntimeError("Use Gunicorn or Waitress instead of the Flask development server")
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(debug=False, host=host, port=port)
