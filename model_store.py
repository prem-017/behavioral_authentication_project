import hashlib
import hmac
import json
import os
import tempfile
from pathlib import Path
from joblib import dump, load


class ManifestIntegrityError(RuntimeError):
    pass


def _manifest_key():
    key = os.getenv("MODEL_MANIFEST_HMAC_KEY")
    if not key:
        raise RuntimeError("MODEL_MANIFEST_HMAC_KEY is required in production")
    if len(key.encode("utf-8")) < 32:
        raise RuntimeError("MODEL_MANIFEST_HMAC_KEY must be at least 32 bytes")
    return key.encode("utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signed_payload(payload):
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    signature = hmac.new(_manifest_key(), body, hashlib.sha256).hexdigest()
    return {"algorithm": "HMAC-SHA256", "body": payload, "signature": signature}


def verify_signed_payload(envelope):
    if (
        not isinstance(envelope, dict)
        or envelope.get("algorithm") != "HMAC-SHA256"
        or not isinstance(envelope.get("body"), dict)
        or not isinstance(envelope.get("signature"), str)
    ):
        raise ManifestIntegrityError("Invalid model manifest format")
    body = json.dumps(envelope["body"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected = hmac.new(_manifest_key(), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, envelope.get("signature", "")):
        raise ManifestIntegrityError("Model manifest HMAC verification failed")
    return envelope["body"]


def atomic_write_json(path, payload, envelope=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = signed_payload(payload) if envelope else payload
    encoded = json.dumps(document, sort_keys=True, indent=2).encode("utf-8")
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False) as target:
        temporary = Path(target.name)
        target.write(encoded)
        target.flush()
        os.fsync(target.fileno())
    temporary.replace(path)


def read_verified_json(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as source:
        envelope = json.load(source)
    payload = verify_signed_payload(envelope)
    if "model_file" in payload:
        model_file = payload["model_file"]
        if not isinstance(model_file, str) or Path(model_file).name != model_file:
            raise ManifestIntegrityError("Invalid model file path in manifest")
        model_path = path.parent / model_file
        actual = sha256(model_path)
        expected = payload.get("model_sha256")
        if not isinstance(expected, str) or not hmac.compare_digest(actual, expected):
            raise ManifestIntegrityError("Model file SHA-256 verification failed")
    return payload


def atomic_save_joblib(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    dump(model, temporary, compress=3)
    temporary.replace(path)
    return sha256(path)


def verified_load_joblib(path, expected_sha256):
    path = Path(path)
    actual = sha256(path)
    if not isinstance(expected_sha256, str) or not hmac.compare_digest(actual, expected_sha256):
        raise ManifestIntegrityError("Joblib model SHA-256 verification failed")
    return load(path)
