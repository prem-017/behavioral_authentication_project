import math

from marshmallow import Schema, ValidationError, fields, post_load, validates_schema

from feature_pipeline import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


class SensorSampleSchema(Schema):
    x = fields.Float(required=True, validate=lambda value: -1e6 <= value <= 1e6)
    y = fields.Float(required=True, validate=lambda value: -1e6 <= value <= 1e6)
    z = fields.Float(required=True, validate=lambda value: -1e6 <= value <= 1e6)
    timestamp_ms = fields.Float(
        required=False,
        validate=lambda value: 0 <= value <= 1e15,
    )


class FeatureVectorSchema(Schema):
    feature_schema_version = fields.String(required=True)
    window_size = fields.Integer(required=True, validate=lambda value: 2 <= value <= 100000)
    features = fields.Dict(
        keys=fields.String(),
        values=fields.Float(),
        required=True,
    )

    @validates_schema
    def validate_features(self, data, **kwargs):
        if data["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
            raise ValidationError("Unsupported feature schema version")
        if set(data["features"]) != set(FEATURE_NAMES):
            raise ValidationError("Feature names do not match the required schema")


class EnrollmentWindowSchema(Schema):
    features = fields.Dict(
        keys=fields.String(),
        values=fields.Float(),
        required=True,
    )

    @validates_schema
    def validate_features(self, data, **kwargs):
        if set(data["features"]) != set(FEATURE_NAMES):
            raise ValidationError("Feature names do not match the required schema")


class AnalyzeSchema(Schema):
    user_id = fields.String(required=False, validate=lambda value: 1 <= len(value) <= 128)
    feature_schema_version = fields.String(required=False)
    window_size = fields.Integer(required=True, validate=lambda value: 2 <= value <= 100000)
    features = fields.Dict(
        keys=fields.String(),
        values=fields.Float(),
        required=False,
    )
    accelerometer = fields.List(
        fields.Nested(SensorSampleSchema),
        required=False,
        validate=lambda value: len(value) > 0,
    )
    gyroscope = fields.List(
        fields.Nested(SensorSampleSchema),
        required=False,
        validate=lambda value: len(value) > 0,
    )

    @validates_schema
    def validate_shape(self, data, **kwargs):
        if data.get("features") is not None:
            if data.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
                raise ValidationError("Unsupported or missing feature schema version")
            if set(data["features"]) != set(FEATURE_NAMES):
                raise ValidationError("Feature names do not match the required schema")
            return
        if data.get("accelerometer") is None and data.get("gyroscope") is None:
            raise ValidationError("Provide features or at least one sensor modality.")
        _validate_timestamps(data.get("accelerometer"), "accelerometer")
        _validate_timestamps(data.get("gyroscope"), "gyroscope")
        accelerometer = data.get("accelerometer")
        gyroscope = data.get("gyroscope")
        if accelerometer is not None and gyroscope is not None:
            accel_timed = "timestamp_ms" in accelerometer[0]
            gyro_timed = "timestamp_ms" in gyroscope[0]
            if accel_timed != gyro_timed:
                raise ValidationError(
                    "Both sensor streams must either include timestamps or omit them"
                )

    @post_load
    def reject_nonfinite(self, data, **kwargs):
        _reject_nonfinite(data)
        return data


class EnrollmentSchema(Schema):
    user_id = fields.String(required=True, validate=lambda value: 1 <= len(value) <= 128)
    device_id = fields.String(required=True, validate=lambda value: 1 <= len(value) <= 128)
    feature_schema_version = fields.String(required=True)
    window_size = fields.Integer(required=True, validate=lambda value: 2 <= value <= 100000)
    windows = fields.List(
        fields.Nested(EnrollmentWindowSchema),
        required=True,
        validate=lambda value: 20 <= len(value) <= 10000,
    )

    @validates_schema
    def validate_schema(self, data, **kwargs):
        if data["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
            raise ValidationError("Unsupported feature schema version")

    @post_load
    def reject_nonfinite(self, data, **kwargs):
        _reject_nonfinite(data)
        return data


def _validate_timestamps(samples, modality):
    if samples is None:
        return
    timestamps = [sample.get("timestamp_ms") for sample in samples]
    present = [timestamp is not None for timestamp in timestamps]
    if any(present) and not all(present):
        raise ValidationError(f"{modality} timestamps must be supplied for every sample")
    if all(present) and any(
        current <= previous for previous, current in zip(timestamps, timestamps[1:])
    ):
        raise ValidationError(f"{modality} timestamps must be strictly increasing")


def _reject_nonfinite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError("Numeric values must be finite.")
    if isinstance(value, list):
        for item in value:
            _reject_nonfinite(item)
    if isinstance(value, dict):
        for item in value.values():
            _reject_nonfinite(item)
