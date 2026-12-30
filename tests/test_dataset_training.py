import csv
import json
import math
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import app as web_app
from behavioral_model import BehavioralAutoencoder
from train_public_dataset import (
    _read_cached_session_features,
    extract_session_features,
    train_dataset,
)
from model_store import read_verified_json

class DatasetTrainingTests(unittest.TestCase):
    def setUp(self):
        self._old_key = os.environ.get("MODEL_MANIFEST_HMAC_KEY")
        os.environ["MODEL_MANIFEST_HMAC_KEY"] = "unit-test-model-signing-key-0001"

    def tearDown(self):
        if self._old_key is None:
            os.environ.pop("MODEL_MANIFEST_HMAC_KEY", None)
        else:
            os.environ["MODEL_MANIFEST_HMAC_KEY"] = self._old_key

    def test_autoencoder_accepts_profile_behavior_and_flags_outlier(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(loc=[1.2, 0.56, 0.31, 0.42, 0.18],
                             scale=[0.16, 0.07, 0.08, 0.09, 0.05],
                             size=(250, 5))
        model = BehavioralAutoencoder().fit(samples)

        self.assertGreaterEqual((model.predict(samples) == 1).mean(), 0.9)
        self.assertEqual(int(model.predict([[8, 8, 8, 8, 8]])[0]), -1)
        self.assertGreater(
            float(model.anomaly_scores([[8, 8, 8, 8, 8]])[0]),
            model.score_threshold,
        )

    def test_score_threshold_is_personalized_to_behavior_distribution(self):
        rng = np.random.default_rng(42)
        first_profile = rng.normal(0, 1, size=(250, 5))
        second_profile = rng.normal(0, 1, size=(250, 5))
        second_profile[:, 0] += np.linspace(-2, 2, len(second_profile))

        first_model = BehavioralAutoencoder().fit(first_profile)
        second_model = BehavioralAutoencoder().fit(second_profile)

        self.assertNotAlmostEqual(
            first_model.score_threshold,
            second_model.score_threshold,
            places=1,
        )

    def _write_sensor_file(self, path, gyroscope=False):
        with path.open("w", newline="", encoding="utf-8") as sensor_file:
            writer = csv.writer(sensor_file)
            writer.writerow(("x", "y", "z"))
            for index in range(80):
                offset = 0.2 if gyroscope else 1.0
                writer.writerow((
                    offset + math.sin(index * 0.17),
                    offset + math.cos(index * 0.11),
                    offset + math.sin(index * 0.23) + 3,
                ))

    def _write_session(self, path):
        path.mkdir(parents=True)
        preprocessed = path / "preprocessed"
        preprocessed.mkdir()
        self._write_sensor_file(preprocessed / "Accelerometer.csv")
        self._write_sensor_file(preprocessed / "Gyroscope.csv", gyroscope=True)

    def test_extracts_overlapping_versioned_features_from_windows(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            session = Path(temporary_dir)
            preprocessed = session / "preprocessed"
            preprocessed.mkdir()
            self._write_sensor_file(preprocessed / "Accelerometer.csv")
            self._write_sensor_file(preprocessed / "Gyroscope.csv", gyroscope=True)

            features = extract_session_features(session, window_size=8)

        self.assertEqual(features.shape, (19, 7))
        self.assertTrue((features >= 0).all())

    def test_reads_sensors_from_preprocessed_session_folder(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            session = Path(temporary_dir) / "participant_session_1"
            preprocessed = session / "preprocessed"
            preprocessed.mkdir(parents=True)
            self._write_sensor_file(preprocessed / "Accelerometer.csv")
            self._write_sensor_file(preprocessed / "Gyroscope.csv", gyroscope=True)

            features = extract_session_features(session, window_size=8)

        self.assertEqual(features.shape, (19, 7))

    def test_skips_session_with_invalid_timestamp_data(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            session = root / "participant_session_1"
            preprocessed = session / "preprocessed"
            preprocessed.mkdir(parents=True)
            (preprocessed / "Accelerometer.csv").write_text(
                "timestamp,x,y,z\n"
                "2,1,1,1\n"
                "1,1,1,1\n",
                encoding="utf-8",
            )

            features = _read_cached_session_features(
                session,
                window_size=8,
                stride=4,
                cache_dir=root / "cache",
            )

        self.assertEqual(features.shape, (0, 7))

    def test_trains_and_writes_participant_profile_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            dataset = root / "public_dataset"
            participant = dataset / "123456" / "123456"
            for session_number in range(1, 6):
                session = participant / f"123456_session_{session_number}"
                session.mkdir(parents=True)
                preprocessed = session / "preprocessed"
                preprocessed.mkdir()
                self._write_sensor_file(preprocessed / "Accelerometer.csv")
                self._write_sensor_file(preprocessed / "Gyroscope.csv", gyroscope=True)
            output = root / "trained_models"

            profiles = train_dataset(dataset, output, window_size=2)
            model_exists = (output / "123456.json").is_file()
            stored = read_verified_json(output / "123456.json")
            model = BehavioralAutoencoder.from_json(stored["model"])

            manifest = read_verified_json(output / "profiles.json")

        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0]["participant_id"], "123456")
        self.assertGreater(profiles[0]["training_windows"], 20)
        self.assertGreater(profiles[0]["validation_windows"], 0)
        self.assertGreater(profiles[0]["calibration_windows"], 0)
        self.assertGreater(profiles[0]["test_windows"], 0)
        self.assertEqual(profiles[0]["feature_schema_version"], "motion-window-v1")
        self.assertTrue(model_exists)
        self.assertIsInstance(model, BehavioralAutoencoder)
        self.assertEqual(manifest["feature_schema_version"], "motion-window-v1")
        self.assertEqual(manifest["profiles"][0]["feature_names"][0], "accel_magnitude_mean")

    def test_api_samples_and_analyzes_a_selected_profile(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            dataset = root / "public_dataset"
            participant = dataset / "123456"
            for session_number in range(1, 6):
                self._write_session(participant / f"123456_session_{session_number}")
            output = root / "trained_models"
            train_dataset(dataset, output, window_size=2)
            stored = read_verified_json(output / "123456.json")
            model = BehavioralAutoencoder.from_json(stored["model"])

            with (
                patch.object(web_app, "DATASET_MODELS_DIR", output),
                patch.object(web_app, "DATASET_PROFILES_FILE", output / "profiles.json"),
                patch.object(web_app, "app_environment", "development"),
                patch.dict(web_app.app.config, {"SECRET_KEY": "test-session-secret"}),
                patch.dict(os.environ, {"AUTH_API_KEYS_JSON": '{"test-key":"analyze"}'}),
                patch.dict(os.environ, {"FLASK_ENV": "development"}),
            ):
                web_app.DATASET_MODEL_CACHE.clear()
                client = web_app.app.test_client()
                client.get("/")
                headers = {}
                profile_response = client.get("/api/profile", headers=headers)
                self.assertEqual(
                    profile_response.get_json()["profiles"][0]["participant_id"],
                    "123456",
                )
                participant_profile = client.get("/api/profile?user_id=123456", headers=headers)
                self.assertEqual(participant_profile.status_code, 200)
                sample = {
                    "accel_magnitude_mean": 1.0,
                    "accel_magnitude_std": 0.1,
                    "gyro_magnitude_mean": 1.0,
                    "gyro_magnitude_std": 0.1,
                    "accel_jerk_rms": 0.1,
                    "accelerometer_missing": 0.0,
                    "gyroscope_missing": 0.0,
                }
                mismatched_window_response = client.post("/api/analyze", json={
                    "user_id": "123456",
                    "feature_schema_version": "motion-window-v1",
                    "window_size": 8,
                    "features": sample,
                }, headers=headers)
                analysis_response = client.post("/api/analyze", json={
                    "user_id": "123456",
                    "feature_schema_version": "motion-window-v1",
                    "window_size": 2,
                    "features": sample,
                }, headers=headers)

        self.assertEqual(mismatched_window_response.status_code, 400)
        self.assertEqual(analysis_response.status_code, 200)
        self.assertEqual(
            set(analysis_response.get_json()["features"]),
            {
                "accel_magnitude_mean",
                "accel_magnitude_std",
                "gyro_magnitude_mean",
                "gyro_magnitude_std",
                "accel_jerk_rms",
                "accelerometer_missing",
                "gyroscope_missing",
            },
        )
        self.assertEqual(
            analysis_response.get_json()["threshold"],
            model.score_threshold,
        )
        self.assertEqual(
            participant_profile.get_json()["threshold"],
            round(model.score_threshold, 2),
        )


if __name__ == "__main__":
    unittest.main()
