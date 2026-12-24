import json
import os
import time
from pathlib import Path

import numpy as np

from model_store import ManifestIntegrityError, read_verified_json, verified_load_joblib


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
        for profile in self.manifest.get("profiles", []):
            participant_id = profile["participant_id"]
            profile_dir = self.profiles_dir / participant_id
            model_path = profile_dir / profile["model_file"]
            model = verified_load_joblib(model_path, profile["model_sha256"])
            self.models[participant_id] = model
            self.profiles[participant_id] = profile

    def predict_feature_vector(self, participant_id, values):
        if participant_id not in self.models:
            raise KeyError(f"No profile for participant {participant_id}")
        profile = self.profiles[participant_id]
        vector = np.asarray(values, dtype=float).reshape(1, -1)
        model = self.models[participant_id]
        if vector.shape[1] != len(profile["feature_names"]):
            raise ValueError(
                f"Expected {len(profile['feature_names'])} features, got {vector.shape[1]}"
            )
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

    def predict_feature_dict(self, participant_id, features):
        profile = self.profiles[participant_id]
        vector = [float(features.get(name, 0.0)) for name in profile["feature_names"]]
        return self.predict_feature_vector(participant_id, vector)


try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi import HTTPException

    app = FastAPI(title="Continuous Behavioral Authentication")
    SERVICE = None
    try:
        SERVICE = BehavioralInferenceService(os.getenv("BEHAVIORAL_PROFILES_DIR", "trained_profiles"))
    except Exception:
        SERVICE = None

    @app.get("/health")
    def health():
        return {"ok": True, "profiles_loaded": 0 if SERVICE is None else len(SERVICE.models)}

    @app.post("/api/analyze/{participant_id}")
    def analyze(participant_id: str, features: dict):
        if SERVICE is None:
            raise HTTPException(status_code=503, detail="Behavioral profiles are not loaded")
        try:
            return {"ok": True, **SERVICE.predict_feature_dict(participant_id, features)}
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.websocket("/ws/analyze/{participant_id}")
    async def websocket_analyze(websocket: WebSocket, participant_id: str):
        await websocket.accept()
        try:
            while True:
                message = await websocket.receive_json()
                if SERVICE is None:
                    await websocket.send_json({"ok": False, "error": "Profiles not loaded"})
                    continue
                result = SERVICE.predict_feature_dict(participant_id, message.get("features", {}))
                await websocket.send_json({"ok": True, **result})
        except WebSocketDisconnect:
            pass
except ImportError:
    app = None
