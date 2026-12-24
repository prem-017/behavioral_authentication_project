# cspell:ignore Ledoit finfo

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


class BehavioralAutoencoder:
    """Shrinkage-Mahalanobis robust behavioral distance model.

    It is serializable as a signed JSON artifact and avoids pickle entirely.
    The name remains for backward-compatible API/tests during migration.
    """
    SCORE_FACTOR = 12.0

    def __init__(self, random_state=42):
        self.scaler = RobustScaler()
        self.precision = None
        self.threshold = None
        self.score_scale = None
        self.random_state = random_state

    def fit(self, samples, genuine_validation=None, impostor_validation=None,
            max_far=0.05, max_frr=0.05):
        values = np.asarray(samples, dtype=float)
        if values.ndim != 2 or values.shape[0] < 20 or values.shape[1] < 1:
            raise ValueError("Training samples must be a 2D matrix with at least 20 rows")
        if not np.isfinite(values).all():
            raise ValueError("Training samples contain non-finite values")

        scaled = self.scaler.fit_transform(values)
        covariance = LedoitWolf().fit(scaled)
        self.precision = covariance.precision_
        training_errors = self._reconstruction_errors(values)

        genuine = training_errors
        impostors = None
        if genuine_validation is not None:
            genuine_validation = np.asarray(genuine_validation, dtype=float)
            genuine = self._reconstruction_errors(genuine_validation)
        if impostor_validation is not None:
            impostors = self._reconstruction_errors(
                np.asarray(impostor_validation, dtype=float)
            )

        if impostors is not None and len(impostors) and len(genuine):
            candidates = np.unique(np.concatenate((genuine, impostors)))
            ranked = []
            for candidate in candidates:
                far = float(np.mean(impostors <= candidate))
                frr = float(np.mean(genuine > candidate))
                balanced_error = (far + frr) / 2
                ranked.append((far > max_far, frr > max_frr, balanced_error, far, frr, candidate))
            feasible = [item for item in ranked if not item[0] and not item[1]]
            chosen = min(feasible or ranked, key=lambda item: (item[0:2] != (False, False), item[2], item[4]))
            self.threshold = float(chosen[5])
        else:
            self.threshold = float(np.percentile(genuine, 95))

        if len(genuine):
            self.score_scale = max(float(np.median(genuine)), np.finfo(float).eps)
        else:
            self.score_scale = np.finfo(float).eps
        return self

    def _get_threshold(self) -> float:
        if self.threshold is None:
            raise RuntimeError("The behavioral model must be fitted first")
        return float(self.threshold)

    def _get_score_scale(self) -> float:
        if self.score_scale is None:
            raise RuntimeError("The behavioral model must be fitted first")
        return float(max(float(self.score_scale), float(np.finfo(float).eps)))

    def _reconstruction_errors(self, samples):
        values = np.asarray(samples, dtype=float)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("Samples must be a finite 2D numeric matrix")
        if getattr(self.scaler, "center_", None) is None or self.precision is None:
            raise RuntimeError("The behavioral model must be fitted first")
        scaled = self.scaler.transform(values)
        differences = scaled - self.scaler.center_
        return np.einsum("ij,jk,ik->i", differences, self.precision, differences)

    def predict(self, samples):
        errors = self._reconstruction_errors(samples)
        return np.where(errors <= self._get_threshold(), 1, -1)

    def decision_function(self, samples):
        return self._get_threshold() - self._reconstruction_errors(samples)

    def anomaly_scores(self, samples):
        errors = self._reconstruction_errors(samples)
        return np.clip(
            self.SCORE_FACTOR * np.log1p(errors / self._get_score_scale()),
            0.0,
            100.0,
        )

    @property
    def score_threshold(self):
        return float(
            self.SCORE_FACTOR * np.log1p(
                self._get_threshold() / self._get_score_scale()
            )
        )

    def to_json(self):
        if self.threshold is None or self.precision is None:
            raise RuntimeError("The behavioral model must be fitted first")
        return {
            "format": "behavioral-mahalanobis-v1",
            "center": self.scaler.center_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "precision": self.precision.tolist(),
            "threshold": float(self.threshold),
            "score_scale": self._get_score_scale(),
            "score_factor": float(self.SCORE_FACTOR),
        }

    @classmethod
    def from_json(cls, payload):
        if payload.get("format") != "behavioral-mahalanobis-v1":
            raise ValueError("Unsupported behavioral model format")
        model = cls()
        model.scaler.center_ = np.asarray(payload["center"], dtype=float)
        model.scaler.scale_ = np.asarray(payload["scale"], dtype=float)
        model.precision = np.asarray(payload["precision"], dtype=float)
        model.threshold = float(payload["threshold"])
        model.score_scale = float(payload["score_scale"])
        return model


class IndividualBehaviorModel:
    """Individual genuine-user anomaly model."""

    SUPPORTED = ("isolation_forest", "one_class_svm", "mahalanobis")

    def __init__(self, algorithm="isolation_forest", random_state=42):
        if algorithm not in self.SUPPORTED:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        self.algorithm = algorithm
        self.random_state = random_state
        self.scaler = RobustScaler()
        self.estimator = None
        self.threshold = None

    def fit(self, genuine_samples):
        values = np.asarray(genuine_samples, dtype=float)
        if values.ndim != 2 or len(values) < 10:
            raise ValueError("At least 10 training samples are required")
        if not np.isfinite(values).all():
            raise ValueError("Training samples contain non-finite values")

        scaled = self.scaler.fit_transform(values)
        if self.algorithm == "isolation_forest":
            self.estimator = IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=self.random_state,
                n_jobs=-1,
            ).fit(scaled)
        elif self.algorithm == "one_class_svm":
            self.estimator = OneClassSVM(kernel="rbf", nu=0.05).fit(scaled)
        else:
            self.estimator = LedoitWolf().fit(scaled)

        errors = self.decision_errors(values)
        self.threshold = float(np.percentile(errors, 95))
        return self

    def decision_errors(self, samples):
        values = np.asarray(samples, dtype=float)
        scaled = values if getattr(self.scaler, "center_", None) is None else self.scaler.transform(values)
        if self.estimator is None:
            raise RuntimeError("The behavioral model must be fitted first")
        if self.algorithm == "isolation_forest":
            if not isinstance(self.estimator, IsolationForest):
                raise RuntimeError("Invalid isolation forest estimator state")
            return -np.asarray(self.estimator.decision_function(scaled), dtype=float)
        if self.algorithm == "one_class_svm":
            if not isinstance(self.estimator, OneClassSVM):
                raise RuntimeError("Invalid one-class SVM estimator state")
            return -np.asarray(self.estimator.decision_function(scaled), dtype=float).ravel()
        if not isinstance(self.estimator, LedoitWolf):
            raise RuntimeError("Invalid Mahalanobis estimator state")

        differences = scaled - self.scaler.center_
        precision = self.estimator.precision_
        return np.einsum("ij,jk,ik->i", differences, precision, differences)

    def anomaly_scores(self, samples):
        return self.decision_errors(samples)

    def predict(self, samples):
        scores = self.anomaly_scores(samples)
        return np.where(scores <= self.threshold, 1, -1)
