import time
import json
import hmac
import hashlib
import pytest

from app.auth import security


@pytest.mark.parametrize('payload',[
    [],None,{'uid':'u','exp':'invalid'},{'uid':['u'],'exp':9999999999},
    {'uid':'u','exp':None},{'uid':'u','exp':True},
])
def test_signed_but_malformed_payload_is_rejected(payload):
    body=security._b64(json.dumps(payload).encode())
    signature=security._b64(hmac.new(security.AUTH_SECRET.encode(),body.encode(),hashlib.sha256).digest())
    assert security.read_token(body+'.'+signature) is None


def test_non_ascii_signature_is_rejected_without_crashing():
    assert security.read_token('a.é') is None


def test_password_round_trip_and_wrong_password():
    stored = security.hash_password("correct horse battery")
    assert security.verify_password("correct horse battery", stored)
    assert not security.verify_password("wrong", stored)


def test_token_round_trip_and_tamper_detection():
    token = security.create_token("user123")
    assert security.read_token(token) == "user123"
    payload, signature = token.rsplit(".", 1)
    assert security.read_token(payload + ".AAAA") is None
    assert security.read_token(None) is None
    assert security.read_token("garbage") is None


def test_expired_token_rejected(monkeypatch=None):
    original = security.AUTH_TOKEN_TTL_SECONDS
    security.AUTH_TOKEN_TTL_SECONDS = -10
    try:
        token = security.create_token("u")
    finally:
        security.AUTH_TOKEN_TTL_SECONDS = original
    assert security.read_token(token) is None
