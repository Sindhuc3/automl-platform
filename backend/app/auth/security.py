"""Password hashing and signed tokens using only the standard library."""
import base64
import hashlib
import hmac
import json
import os
import time

from app.config import AUTH_SECRET, AUTH_TOKEN_TTL_SECONDS


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_b64, digest_b64 = stored.split("$")
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
    except Exception:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return hmac.compare_digest(actual, expected)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(user_id: str) -> str:
    payload = _b64(json.dumps({"uid": user_id, "exp": int(time.time()) + AUTH_TOKEN_TTL_SECONDS}).encode())
    signature = _b64(hmac.new(AUTH_SECRET.encode(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{signature}"


def read_token(token: str | None):
    """Return the user id for a valid, unexpired token, otherwise None."""
    if not isinstance(token, str) or "." not in token:
        return None
    payload, signature = token.rsplit(".", 1)
    expected = _b64(hmac.new(AUTH_SECRET.encode(), payload.encode(), hashlib.sha256).digest())
    if not signature.isascii() or not hmac.compare_digest(signature, expected):
        return None
    try:
        data = json.loads(_unb64(payload))
        if not isinstance(data, dict):
            return None
        uid = data.get("uid")
        expiry = data.get("exp")
        if not isinstance(uid, str) or not uid or isinstance(expiry, bool):
            return None
        if int(expiry) <= time.time():
            return None
    except (ValueError, TypeError, OverflowError, UnicodeError):
        return None
    return uid
