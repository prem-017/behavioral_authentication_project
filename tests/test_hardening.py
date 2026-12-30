import hashlib
import os
import re
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import jwt
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app as web_app
import inference
from data_retention import purge_expired_data
from evaluation import calibrate_threshold, evaluate_scores
from feature_pipeline import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_sensor_window_features,
    extract_sliding_windows,
)
from security import AuthError, decode_bearer_token
from train import _session_partitions
from validation import AnalyzeSchema


class HardeningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _feature(self, offset=0.0):
        return {
            "accel_magnitude_mean": 1.0 + offset,
            "accel_magnitude_std": 0.1,
            "gyro_magnitude_mean": 0.5 + offset,
            "gyro_magnitude_std": 0.05,
            "accel_jerk_rms": 0.02,
            "accelerometer_missing": 0.0,
            "gyroscope_missing": 0.0,
        }

    def test_existing_database_migration_does_not_assign_legacy_samples(self):
        database = self.root / "legacy.db"
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE feature_samples (
                    id INTEGER PRIMARY KEY,
                    swipe_velocity REAL,
                    tap_pressure REAL,
                    stroke_curvature REAL,
                    hold_time REAL,
                    orientation_micro_dynamics REAL,
                    label TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "INSERT INTO feature_samples (swipe_velocity, label) VALUES (1.2, 'legitimate')"
            )
        with patch.object(web_app, "DB", database):
            web_app.init_db()
            samples = web_app.load_samples("unverified-user")
        self.assertEqual(samples.shape, (0, len(FEATURE_NAMES)))
        with closing(sqlite3.connect(database)) as connection, connection:
            self.assertIsNone(
                connection.execute(
                    "SELECT user_id FROM feature_samples WHERE id=1"
                ).fetchone()[0]
            )

    def test_samples_are_read_only_for_their_owner(self):
        database = self.root / "profiles.db"
        with patch.object(web_app, "DB", database):
            web_app.init_db()
            with closing(sqlite3.connect(database)) as connection, connection:
                web_app.save_samples(
                    connection,
                    np.asarray([[self._feature()[name] for name in FEATURE_NAMES]]),
                    "user-a",
                    "device-a",
                    256,
                )
                web_app.save_samples(
                    connection,
                    np.asarray([[self._feature(1.0)[name] for name in FEATURE_NAMES]]),
                    "user-b",
                    "device-b",
                    256,
                )
            self.assertEqual(len(web_app.load_samples("user-a")), 1)
            self.assertEqual(len(web_app.load_samples("user-b")), 1)
            self.assertFalse(
                np.array_equal(
                    web_app.load_samples("user-a"),
                    web_app.load_samples("user-b"),
                )
            )

    def test_flask_rejects_unauthenticated_and_cross_user_analysis(self):
        feature_payload = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "window_size": 256,
            "features": self._feature(),
        }
        client = web_app.app.test_client()
        denied = client.post(
            "/api/analyze",
            json={**feature_payload, "user_id": "victim"},
        )
        self.assertEqual(denied.status_code, 401)

        with patch.dict(
            os.environ,
            {
                "FLASK_ENV": "production",
                "AUTH_API_KEYS_JSON": '{"analysis-test-key":"analyze"}',
            },
        ):
            denied = client.post(
                "/api/analyze",
                json={**feature_payload, "user_id": "victim"},
                headers={"X-API-Key": "analysis-test-key"},
            )
        self.assertEqual(denied.status_code, 403)

    def test_jwt_signature_expiry_issuer_and_audience_are_checked(self):
        now = int(time.time())
        settings = {
            "JWT_PUBLIC_KEY": "test-signing-key",
            "JWT_ALGORITHMS": "HS256",
            "JWT_ISSUER": "test-issuer",
            "JWT_AUDIENCE": "test-api",
        }
        with patch.dict(os.environ, settings):
            valid = jwt.encode(
                {
                    "sub": "user-a",
                    "roles": ["analyze"],
                    "iss": "test-issuer",
                    "aud": "test-api",
                    "iat": now,
                    "exp": now + 60,
                },
                "test-signing-key",
                algorithm="HS256",
            )
            self.assertEqual(decode_bearer_token(valid)["sub"], "user-a")
            expired = jwt.encode(
                {
                    "sub": "user-a",
                    "roles": ["analyze"],
                    "iss": "test-issuer",
                    "aud": "test-api",
                    "iat": now - 120,
                    "exp": now - 60,
                },
                "test-signing-key",
                algorithm="HS256",
            )
            with self.assertRaises(AuthError):
                decode_bearer_token(expired)
            missing_issuer_audience = jwt.encode(
                {"sub": "user-a", "exp": now + 60},
                "test-signing-key",
                algorithm="HS256",
            )
            with self.assertRaises(AuthError):
                decode_bearer_token(missing_issuer_audience)

    def test_fastapi_requires_auth_for_http_and_websocket(self):
        payload = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "window_size": 256,
            "features": self._feature(),
        }
        with (
            patch.object(inference, "BehavioralInferenceService", return_value=object()),
            TestClient(inference.app) as client,
        ):
            response = client.post("/api/analyze/12345", json=payload)
            self.assertEqual(response.status_code, 401)
            with self.assertRaises(WebSocketDisconnect) as error:
                with client.websocket_connect("/ws/analyze/12345"):
                    pass
        self.assertEqual(error.exception.code, 4401)

    def test_fastapi_rejects_cross_user_model_access(self):
        payload = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "window_size": 256,
            "features": self._feature(),
        }
        with (
            patch.object(inference, "BehavioralInferenceService", return_value=object()),
            patch.object(
                inference,
                "decode_bearer_token",
                return_value={"sub": "user-a", "roles": ["analyze"]},
            ),
            TestClient(inference.app) as client,
        ):
            response = client.post(
                "/api/analyze/12345",
                json=payload,
                headers={"Authorization": "Bearer test-token"},
            )
        self.assertEqual(response.status_code, 403)

    def test_fastapi_feature_window_must_match_profile(self):
        class FakeModel:
            threshold = 0.5

            def anomaly_scores(self, vector):
                return np.asarray([0.1])

        service = object.__new__(inference.BehavioralInferenceService)
        service.models = {"user-a": FakeModel()}
        service.profiles = {"user-a": {"window_size": 8}}
        payload = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "window_size": 16,
            "features": self._feature(),
        }
        with self.assertRaisesRegex(ValueError, "window size"):
            service.predict_feature_dict("user-a", payload)
        payload["window_size"] = 8
        self.assertTrue(service.predict_feature_dict("user-a", payload)["access"])

    def test_window_extraction_matches_live_feature_extraction(self):
        accel = np.asarray([[index / 10, 0.2, 1.0] for index in range(16)])
        gyro = np.asarray([[0.1, index / 20, 0.5] for index in range(16)])
        windows = extract_sliding_windows(accel, gyro, window_size=8, stride=4)
        first_live = extract_sensor_window_features(
            [
                {"x": row[0], "y": row[1], "z": row[2]}
                for row in accel[:8]
            ],
            [
                {"x": row[0], "y": row[1], "z": row[2]}
                for row in gyro[:8]
            ],
            expected_window_size=8,
        )
        self.assertEqual(windows.shape, (3, len(FEATURE_NAMES)))
        np.testing.assert_allclose(
            windows[0],
            [first_live[name] for name in FEATURE_NAMES],
        )

    def test_missing_modality_is_explicit_and_malformed_sensor_data_rejected(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            extract_sensor_window_features()
        features = extract_sensor_window_features(
            [{"x": index, "y": 1, "z": 2} for index in range(3)],
            None,
        )
        self.assertEqual(features["accelerometer_missing"], 0.0)
        self.assertEqual(features["gyroscope_missing"], 1.0)
        with self.assertRaises(ValueError):
            extract_sensor_window_features([{"x": 1, "y": 2}], None)
        with self.assertRaisesRegex(ValueError, "Expected exactly"):
            extract_sensor_window_features(
                [{"x": index, "y": 1, "z": 2} for index in range(3)],
                None,
                expected_window_size=2,
            )

    def test_sensor_schema_rejects_missing_axes_and_bad_timestamps(self):
        valid = {
            "window_size": 2,
            "accelerometer": [
                {"x": 0.1, "y": 0.2, "z": 0.3, "timestamp_ms": 1},
                {"x": 0.2, "y": 0.3, "z": 0.4, "timestamp_ms": 2},
            ]
        }
        AnalyzeSchema().load(valid)
        with self.assertRaises(Exception):
            AnalyzeSchema().load(
                {
                    "window_size": 2,
                    "accelerometer": [
                        {"x": 0.1, "y": 0.2},
                        {"x": 0.2, "y": 0.3},
                    ],
                }
            )
        with self.assertRaises(Exception):
            AnalyzeSchema().load(
                {
                    "window_size": 2,
                    "accelerometer": [
                        {"x": 0, "y": 0, "z": 0, "timestamp_ms": 2},
                        {"x": 0, "y": 0, "z": 0, "timestamp_ms": 1},
                    ]
                }
            )

    def test_evaluation_uses_distinct_session_partitions_and_defined_metrics(self):
        sessions = [(f"session_{index}", np.ones((2, len(FEATURE_NAMES)))) for index in range(1, 6)]
        partitions = _session_partitions(sessions)
        names = [name for group in partitions.values() for name, _ in group]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), {name for name, _ in sessions})

        threshold = calibrate_threshold([0.1, 0.2, 0.3], [0.8, 0.9, 1.0])
        report = evaluate_scores(
            [0.1, 0.2],
            [0.8, 0.9],
            threshold,
            genuine_groups=["session-a", "session-b"],
            impostor_groups=["other-a", "other-b"],
        )
        self.assertEqual(report["evaluation_status"], "independent_test")
        self.assertIsNotNone(report["false_acceptance_rate_95ci"])
        self.assertEqual(
            report["false_acceptance_rate_95ci"]["method"],
            "session_cluster_bootstrap",
        )
        incomplete = evaluate_scores([], [0.1], 0.2)
        self.assertIsNone(incomplete["equal_error_rate"])
        self.assertIsNone(incomplete["false_rejection_rate"])
        self.assertIsNone(incomplete["roc_auc"])

    def test_retention_deletes_expired_rows_and_invalidates_profile(self):
        database = self.root / "retention.db"
        models = self.root / "user_profiles"
        models.mkdir()
        with patch.object(web_app, "DB", database):
            web_app.init_db()
        with self.assertRaises(ValueError):
            purge_expired_data(1.5, database=database, models_dir=models)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                """
                INSERT INTO feature_samples
                (user_id, device_id, feature_schema_version, features_json)
                VALUES ('user-a', 'device-a', ?, '{}')
                """,
                (FEATURE_SCHEMA_VERSION,),
            )
            connection.execute(
                "UPDATE feature_samples SET created_at=datetime('now', '-60 days')"
            )
        model = models / f"{hashlib.sha256(b'user-a').hexdigest()}.json"
        model.write_text("test", encoding="utf-8")
        result = purge_expired_data(30, database=database, models_dir=models)
        self.assertEqual(result["deleted_samples"], 1)
        self.assertEqual(result["invalidated_models"], 1)
        self.assertFalse(model.exists())

    def test_production_configuration_rejects_missing_secrets(self):
        with patch.dict(
            os.environ,
            {"FLASK_ENV": "production"},
            clear=True,
        ):
            with self.assertRaises(RuntimeError):
                web_app.validate_production_config()

    def test_documentation_and_container_release_checks(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"^(<<<<<<<|=======|>>>>>>>)", readme, re.MULTILINE))
        dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("BIND=0.0.0.0:8000", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")
        for sensitive in (".env", "public_dataset", "trained_models", "trained_profiles"):
            self.assertIn(sensitive, dockerignore)


if __name__ == "__main__":
    unittest.main()
