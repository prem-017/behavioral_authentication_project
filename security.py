import hmac
import json
import os
import time
from functools import wraps
from pathlib import Path

import jwt
from flask import abort, request, session


class AuthError(Exception):
    pass


def _api_keys():
    raw = os.getenv("AUTH_API_KEYS_JSON", "")
    if not raw:
        return {}
    try:
        keys = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("AUTH_API_KEYS_JSON must be valid JSON") from exc
    if not isinstance(keys, dict) or any(
        not isinstance(key, str)
        or not key
        or not isinstance(role, str)
        or not role
        for key, role in keys.items()
    ):
        raise RuntimeError("AUTH_API_KEYS_JSON must map non-empty keys to roles")
    return keys


def _read_public_key():
    configured = os.getenv("JWT_PUBLIC_KEY")
    if not configured:
        raise AuthError("JWT authentication is not configured")
    key_path = Path(configured)
    if "-----BEGIN" not in configured and key_path.is_file():
        return key_path.read_text(encoding="utf-8")
    return configured


def decode_bearer_token(token):
    if not isinstance(token, str) or not token.strip():
        raise AuthError("A bearer token is required")
    algorithms = [
        item.strip()
        for item in os.getenv("JWT_ALGORITHMS", "RS256").split(",")
        if item.strip()
    ]
    if not algorithms:
        raise RuntimeError("JWT_ALGORITHMS must contain at least one algorithm")
    issuer = os.getenv("JWT_ISSUER")
    audience = os.getenv("JWT_AUDIENCE")
    try:
        claims = jwt.decode(
            token.strip(),
            _read_public_key(),
            algorithms=algorithms,
            issuer=issuer or None,
            audience=audience or None,
            options={
                "require": ["sub", "exp"],
                "require_iss": bool(issuer),
                "require_aud": bool(audience),
            },
        )
    except (jwt.PyJWTError, OSError) as exc:
        raise AuthError("Invalid bearer token") from exc
    if not isinstance(claims.get("sub"), str) or not claims["sub"]:
        raise AuthError("Bearer token subject is invalid")
    roles = claims.get("roles", [])
    if not isinstance(roles, list) or any(not isinstance(role, str) for role in roles):
        raise AuthError("Bearer token roles are invalid")
    return claims


def validate_production_config():
    if os.getenv("FLASK_ENV", "development") != "production":
        return
    required = ("JWT_PUBLIC_KEY", "JWT_ISSUER", "JWT_AUDIENCE", "MODEL_MANIFEST_HMAC_KEY")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "Production configuration is missing: " + ", ".join(missing)
        )
    signing_key = os.getenv("MODEL_MANIFEST_HMAC_KEY", "").encode("utf-8")
    if len(signing_key) < 32 or "replace-with" in signing_key.decode("utf-8").lower():
        raise RuntimeError("Production MODEL_MANIFEST_HMAC_KEY must be a non-placeholder 32-byte secret")
    storage_uri = os.getenv("RATELIMIT_STORAGE_URL", "")
    if not storage_uri.startswith(("redis://", "rediss://")):
        raise RuntimeError("Production RATELIMIT_STORAGE_URL must use Redis")
    public_key = _read_public_key()
    if "-----BEGIN" not in public_key:
        raise RuntimeError("Production JWT_PUBLIC_KEY must contain a PEM key or point to a PEM file")
    api_keys = _api_keys()
    if any(key in {"dev-browser-key", "replace-with-random-api-key"} for key in api_keys):
        raise RuntimeError("Production API keys must not use documented placeholders")


def require_auth(required_role=None):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            claims = None
            authorization = request.headers.get("Authorization", "")
            if authorization.startswith("Bearer "):
                try:
                    claims = decode_bearer_token(authorization[7:].strip())
                except AuthError:
                    abort(401, description="Invalid bearer token")
            else:
                supplied = request.headers.get("X-API-Key", "")
                keys = _api_keys()
                for candidate, candidate_role in keys.items():
                    if hmac.compare_digest(supplied, candidate):
                        claims = {"sub": "api-client", "roles": [candidate_role]}
                        break
                if claims is None and (
                    os.getenv("FLASK_ENV", "development") != "production"
                    and session.get("development_session") is True
                ):
                    claims = {"sub": "development-browser", "roles": ["analyze"]}

            if claims is None:
                abort(401, description="Authentication required")
            if required_role:
                roles = claims.get("roles", [])
                if required_role not in roles and "admin" not in roles:
                    abort(403, description="Insufficient authorization")
            setattr(request, "auth_claims", claims)
            return view(*args, **kwargs)

        return wrapped

    return decorator


def generate_enrollment_token(subject, ttl_seconds=900):
    if not isinstance(subject, str) or not subject:
        raise ValueError("A non-empty subject is required")
    if not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool) or ttl_seconds < 1:
        raise ValueError("ttl_seconds must be a positive integer")
    private_key = os.getenv("JWT_PRIVATE_KEY")
    issuer = os.getenv("JWT_ISSUER", "behavioral-auth")
    audience = os.getenv("JWT_AUDIENCE", "behavioral-api")
    if not private_key:
        raise RuntimeError("JWT_PRIVATE_KEY is required to issue enrollment tokens")
    return jwt.encode(
        {
            "sub": subject,
            "iss": issuer,
            "aud": audience,
            "iat": int(time.time()),
            "exp": int(time.time()) + ttl_seconds,
            "roles": ["enroll"],
        },
        private_key,
        algorithm="RS256",
    )
