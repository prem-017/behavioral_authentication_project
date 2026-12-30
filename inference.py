import os
import re
import threading
import time
import hashlib
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from behavioral_model import IndividualBehaviorModel
from feature_pipeline import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from model_store import read_verified_json, verified_load_joblib
from security import AuthError, decode_bearer_token, validate_production_config


class FeaturePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_schema_version: str
    window_size: int = Field(strict=True, ge=2, le=100000)
    features: dict[str, float]

    @model_validator(mode="after")
    def validate_feature_contract(self):
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported feature schema version")
        if set(self.features) != set(FEATURE_NAMES):
            raise ValueError("Feature names do not match the required schema")
        values = np.asarray([self.features[name] for name in FEATURE_NAMES], dtype=float)
        if not np.isfinite(values).all() or np.any(np.abs(values) > 1e6):
            raise ValueError("Features must be finite and within the supported range")
        return self


class FixedWindowRateLimiter:
    def __init__(self, storage_uri, limit, window_seconds=60):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Rate limit must be a positive integer")
        self.limit = limit
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._counts = {}
        self._redis = None
        if storage_uri.startswith(("redis://", "rediss://")):
            import redis

            self._redis = redis.Redis.from_url(storage_uri)

    def allow(self, subject):
        now = time.time()
        bucket = int(now // self.window_seconds)
        if self._redis is not None:
            subject_hash = hashlib.sha256(subject.encode("utf-8")).hexdigest()
            key = f"behavioral-inference:{subject_hash}:{bucket}"
            count = self._redis.incr(key)
            if count == 1:
                self._redis.expire(key, self.window_seconds + 1)
            return count <= self.limit

        with self._lock:
            expired = [key for key, (_, deadline) in self._counts.items() if deadline <= now]
            for key in expired:
                del self._counts[key]
            key = (subject, bucket)
            count, deadline = self._counts.get(
                key, (0, (bucket + 1) * self.window_seconds)
            )
            count += 1
            self._counts[key] = (count, deadline)
            return count <= self.limit


class BehavioralInferenceService:
    def __init__(self, profiles_dir):
        self.profiles_dir = Path(profiles_dir)
        self.models = {}
        self.profiles = {}
        self._load_manifest()

    def _load_manifest(self):
        manifest_path = self.profiles_dir / "profiles.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.manifest = read_verified_json(manifest_path)
        if self.manifest.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError("Profile manifest feature schema is incompatible")
        for profile in self.manifest.get("profiles", []):
            participant_id = profile.get("participant_id")
            model_file = profile.get("model_file")
            if (
                not isinstance(participant_id, str)
                or not re.fullmatch(r"\d+", participant_id)
                or profile.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
                or profile.get("feature_names") != list(FEATURE_NAMES)
                or isinstance(profile.get("window_size"), bool)
                or not isinstance(profile.get("window_size"), int)
                or not 2 <= profile["window_size"] <= 100000
                or not isinstance(model_file, str)
                or Path(model_file).name != model_file
            ):
                raise ValueError("Invalid or incompatible participant profile")
            profile_dir = self.profiles_dir / participant_id
            model_path = profile_dir / model_file
            model = verified_load_joblib(model_path, profile["model_sha256"])
            if not isinstance(model, IndividualBehaviorModel):
                raise ValueError("Unsupported participant model type")
            if model.scaler.center_.shape[0] != len(FEATURE_NAMES):
                raise ValueError("Participant model feature dimension is incompatible")
            self.models[participant_id] = model
            self.profiles[participant_id] = profile

    def predict_feature_vector(self, participant_id, values):
        if participant_id not in self.models:
            raise KeyError(f"No profile for participant {participant_id}")
        vector = np.asarray(values, dtype=float).reshape(1, -1)
        if vector.shape[1] != len(FEATURE_NAMES) or not np.isfinite(vector).all():
            raise ValueError("Feature vector does not match the active feature schema")
        model = self.models[participant_id]
        started = time.perf_counter()
        score = float(model.anomaly_scores(vector)[0])
        latency_ms = (time.perf_counter() - started) * 1000
        return {
            "participant_id": participant_id,
            "prediction": "GENUINE" if score <= model.threshold else "IMPOSTOR",
            "anomaly_score": score,
            "threshold": float(model.threshold),
            "access": score <= model.threshold,
            "inference_latency_ms": latency_ms,
        }

    def predict_feature_dict(self, participant_id, payload):
        validated = FeaturePayload.model_validate(payload)
        if participant_id not in self.profiles:
            raise KeyError(f"No profile for participant {participant_id}")
        if validated.window_size != self.profiles[participant_id]["window_size"]:
            raise ValueError("Feature window size does not match the trained profile")
        vector = [validated.features[name] for name in FEATURE_NAMES]
        return self.predict_feature_vector(participant_id, vector)


app = FastAPI(title="Continuous Behavioral Authentication")
SERVICE = None
RATE_LIMITER = FixedWindowRateLimiter(
    os.getenv("RATELIMIT_STORAGE_URL", "memory://"),
    int(os.getenv("FASTAPI_RATE_LIMIT_PER_MINUTE", "60")),
)


@app.on_event("startup")
def load_inference_service():
    global SERVICE
    if os.getenv("FLASK_ENV", "development") == "production":
        validate_production_config()
    SERVICE = BehavioralInferenceService(
        os.getenv("BEHAVIORAL_PROFILES_DIR", "trained_profiles")
    )


def _claims_from_header(authorization):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Bearer authentication required")
    try:
        claims = decode_bearer_token(authorization[7:].strip())
    except AuthError as error:
        raise HTTPException(status_code=401, detail="Invalid bearer token") from error
    roles = claims.get("roles", [])
    if "analyze" not in roles and "admin" not in roles:
        raise HTTPException(status_code=403, detail="Insufficient authorization")
    return claims


def _authorize_participant(claims, participant_id):
    if participant_id != claims.get("sub") and "admin" not in claims.get("roles", []):
        raise HTTPException(status_code=403, detail="Cannot access another user's profile")


def _require_rate_limit(subject):
    if not RATE_LIMITER.allow(subject):
        raise HTTPException(status_code=429, detail="Inference rate limit exceeded")


@app.get("/health")
def health():
    if SERVICE is None:
        raise HTTPException(status_code=503, detail="Inference profiles are not ready")
    return {"ok": True}


@app.post("/api/analyze/{participant_id}")
def analyze(
    participant_id: str,
    payload: FeaturePayload,
    authorization: str | None = Header(default=None),
):
    claims = _claims_from_header(authorization)
    _authorize_participant(claims, participant_id)
    _require_rate_limit(claims["sub"])
    if SERVICE is None:
        raise HTTPException(status_code=503, detail="Behavioral profiles are not loaded")
    try:
        return {"ok": True, **SERVICE.predict_feature_dict(participant_id, payload.model_dump())}
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (TypeError, ValueError, ValidationError) as error:
        raise HTTPException(status_code=422, detail="Invalid feature payload") from error


@app.websocket("/ws/analyze/{participant_id}")
async def websocket_analyze(websocket: WebSocket, participant_id: str):
    try:
        claims = _claims_from_header(websocket.headers.get("authorization"))
    except HTTPException as error:
        await websocket.close(code=4401 if error.status_code == 401 else 4403)
        return
    if participant_id != claims.get("sub") and "admin" not in claims.get("roles", []):
        await websocket.close(code=4403)
        return
    if SERVICE is None:
        await websocket.close(code=1013)
        return

    await websocket.accept()
    try:
        while True:
            try:
                message = await websocket.receive_json()
            except ValueError:
                await websocket.send_json(
                    {"ok": False, "error": "Invalid JSON payload"}
                )
                continue
            if len(json.dumps(message, separators=(",", ":")).encode("utf-8")) > int(
                os.getenv("MAX_REQUEST_BYTES", "1048576")
            ):
                await websocket.send_json(
                    {"ok": False, "error": "Feature payload is too large"}
                )
                continue
            if not RATE_LIMITER.allow(claims["sub"]):
                await websocket.close(code=4429)
                return
            try:
                result = SERVICE.predict_feature_dict(participant_id, message)
            except (TypeError, ValueError, ValidationError):
                await websocket.send_json(
                    {"ok": False, "error": "Invalid feature payload"}
                )
                continue
            except KeyError:
                await websocket.close(code=4404)
                return
            await websocket.send_json({"ok": True, **result})
    except WebSocketDisconnect:
        return
