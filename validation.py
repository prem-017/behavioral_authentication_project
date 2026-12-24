import math

from marshmallow import Schema, fields, post_load, validates_schema, ValidationError


FEATURE_NAMES = (
    "accel_magnitude_mean",
    "accel_magnitude_std",
    "gyro_magnitude_mean",
    "gyro_magnitude_std",
    "accel_jerk_rms",
)


class TouchEventSchema(Schema):
    x = fields.Float(required=True, validate=lambda value: -10000 <= value <= 10000)
    y = fields.Float(required=True, validate=lambda value: -10000 <= value <= 10000)
    timestamp_ms = fields.Float(required=True, validate=lambda value: 0 <= value <= 1e15)
    pressure = fields.Float(required=False, validate=lambda value: 0 <= value <= 1.0)
    type = fields.String(required=False, validate=lambda value: value in {"down", "move", "up"})


class AnalyzeSchema(Schema):
    user_id = fields.String(required=False, validate=lambda value: value.isdigit())
    features = fields.List(fields.Float(), required=False)
    accelerometer = fields.List(fields.Dict(), required=False)
    gyroscope = fields.List(fields.Dict(), required=False)
    touch_events = fields.List(fields.Nested(TouchEventSchema), required=False)
    application_context = fields.Dict(required=False)

    @validates_schema
    def validate_shape(self, data, **kwargs):
        if data.get("features") is None and data.get("accelerometer") is None:
            raise ValidationError("Provide features or accelerometer and gyroscope data.")
        if data.get("features") is not None and len(data["features"]) != 5:
            raise ValidationError("Exactly five feature values are required.")

    @post_load
    def reject_nonfinite(self, data, **kwargs):
        def visit(value):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValidationError("Numeric values must be finite.")
            if isinstance(value, list):
                for item in value:
                    visit(item)
            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
        visit(data)
        return data


class EnrollmentSchema(Schema):
    user_id = fields.String(required=True, validate=lambda value: len(value) <= 128)
    device_id = fields.String(required=True, validate=lambda value: len(value) <= 128)
    windows = fields.List(fields.Dict(), required=True, validate=lambda value: 20 <= len(value) <= 10000)

    @post_load
    def reject_nonfinite(self, data, **kwargs):
        def visit(value):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValidationError("Numeric values must be finite.")
            if isinstance(value, list):
                for item in value:
                    visit(item)
            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
        visit(data)
        return data


def reject_non_finite_schema_error(value, **kwargs):
    raise ValidationError("Numeric values must be finite and within allowed ranges.")
