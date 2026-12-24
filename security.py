import os
import hmac
import hashlib
import json
import secrets
from functools import wraps

import jwt
from flask import abort, request


class AuthError(Exception):
    pass


def _api_keys():
    raw = os.getenv("AUTH_API_KEYS_JSON", "")
    if not raw:
        if os.getenv("FLASK_ENV", "development") != "production":
            browser_key = os.getenv("BEHAVIORAL_API_KEY", "dev-browser-key")
            return {browser_key: "analyze"}
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("AUTH_API_KEYS_JSON must be valid JSON") from exc


def _verify_jwt(token):
    public_key = os.getenv("JWT_PUBLIC_KEY")
    if not public_key:
        raise AuthError("JWT authentication is not configured")
    algorithms = os.getenv("JWT_ALGORITHMS", "RS256").split(",")
    issuer = os.getenv("JWT_ISSUER")
    audience = os.getenv("JWT_AUDIENCE")
    options = {"require": ["sub", "exp"]}
    return jwt.decode(
        token,
        public_key,
        algorithms=algorithms,
        issuer=issuer or None,
        audience=audience or None,
        options=options,
    )


def require_auth(required_role=None):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            claims = None
            authorization = request.headers.get("Authorization", "")
            if authorization.startswith("Bearer "):
                try:
                    claims = _verify_jwt(authorization[7:].strip())
                except (jwt.PyJWTError, AuthError) as exc:
                    abort(401, description="Invalid bearer token")
            else:
                supplied = request.headers.get("X-API-Key", "")
                keys = _api_keys()
                role = None
                if supplied:
                    for candidate, candidate_role in keys.items():
                        if hmac.compare_digest(supplied, candidate):
                            role = candidate_role
                            break
                if role is not None:
                    claims = {"sub": "api-client", "roles": [role]}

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
    private_key = os.getenv("JWT_PRIVATE_KEY")
    issuer = os.getenv("JWT_ISSUER", "behavioral-auth")
    audience = os.getenv("JWT_AUDIENCE", "behavioral-api")
    if not private_key:
        raise RuntimeError("JWT_PRIVATE_KEY is required to issue enrollment tokens")
    import time
    return jwt.encode({
        "sub": subject,
        "iss": issuer,
        "aud": audience,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
        "roles": ["enroll"],
    }, private_key, algorithm="RS256")
