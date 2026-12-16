import re
import uuid
from pymongo.errors import DuplicateKeyError
from datetime import datetime, timezone

from app.database.mongodb import (
    automl_runs_collection, datasets_collection, users_collection,
)
from .security import create_token, hash_password, verify_password

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

GUEST_MAX_DATASETS = "Unlimited"
GUEST_MAX_RUNS = "Unlimited"


def _public(user: dict) -> dict:
    return {"user_id": user["user_id"], "name": user.get("name"), "email": user["email"]}


def _claim_guest_data(guest_id: str | None, user_id: str) -> int:
    """Move everything a guest created into the new account."""
    if not guest_id:
        return 0
    old, new, moved = f"guest:{guest_id}", f"user:{user_id}", 0
    for collection, key_field in ((datasets_collection, "dataset_id"), (automl_runs_collection, "run_id")):
        for doc in list(collection.find({"owner": old}, {"_id": 0, key_field: 1})):
            collection.update_one({key_field: doc[key_field]}, {"$set": {"owner": new}})
            moved += 1
    return moved


def register(name: str, email: str, password: str, guest_id: str | None = None) -> dict:
    email = (email or "").strip().lower()
    name = (name or "").strip()
    if not EMAIL_RE.match(email):
        raise ValueError("Please enter a valid email address.")
    if len(password or "") < 8:
        raise ValueError("Password must be at least 8 characters.")
    if users_collection.find_one({"email": email}, {"_id": 0}):
        raise ValueError("An account with this email already exists. Try logging in.")
    user = {"user_id": uuid.uuid4().hex[:16], "name": name or email.split("@")[0], "email": email,
            "password_hash": hash_password(password), "created_at": datetime.now(timezone.utc)}
    try:
        users_collection.insert_one(dict(user))
    except DuplicateKeyError as exc:
        # The unique email index can win a race after the pre-insert lookup.
        raise ValueError("An account with this email already exists. Try logging in.") from exc
    moved = _claim_guest_data(guest_id, user["user_id"])
    return {"token": create_token(user["user_id"]), "user": _public(user), "claimed_items": moved}


def login(email: str, password: str, guest_id: str | None = None) -> dict:
    email = (email or "").strip().lower()
    user = users_collection.find_one({"email": email}, {"_id": 0})
    if not user or not verify_password(password or "", user["password_hash"]):
        raise ValueError("Incorrect email or password.")
    moved = _claim_guest_data(guest_id, user["user_id"])
    return {"token": create_token(user["user_id"]), "user": _public(user), "claimed_items": moved}


def get_user(user_id: str | None):
    if not user_id:
        return None
    user = users_collection.find_one({"user_id": user_id}, {"_id": 0})
    return _public(user) if user else None
