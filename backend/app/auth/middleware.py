"""Identity + access-control middleware.

* Accounts: ``Authorization: Bearer <token>`` -> owner ``user:<id>``
* Guests:   ``X-Guest-Id: <random id>``        -> owner ``guest:<id>``
* Browser downloads cannot send headers, so ``?access_token=`` / ``?guest_id=``
  are accepted as a fallback.

A dataset or run that has an owner can only be opened by that owner. Guests are
limited in how many datasets and runs they can create.
"""
import re

from starlette.responses import JSONResponse
from pymongo.errors import PyMongoError

from app.database.mongodb import automl_runs_collection, datasets_collection
from .context import current_is_guest, current_owner
from .security import read_token

_DATASET_PATH = re.compile(r"^/api/datasets/([^/]+)")
_RUN_PATH = re.compile(r"^/api/runs/([^/]+)")


def resolve_identity(request):
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.lower().startswith("bearer ") else request.query_params.get("access_token")
    uid = read_token(token)
    if uid:
        return f"user:{uid}", False
    guest = request.headers.get("x-guest-id") or request.query_params.get("guest_id")
    if guest and re.fullmatch(r"[A-Za-z0-9_-]{8,64}", guest):
        return f"guest:{guest}", True
    return None, True


def _not_found():
    return JSONResponse({"detail": "Not found."}, status_code=404)


def _denied(owner, doc):
    stored = (doc or {}).get("owner")
    return bool(doc) and stored is not None and stored != owner


async def identity_middleware(request, call_next):
    if request.method == "OPTIONS":
        return await call_next(request)
    owner, is_guest = resolve_identity(request)
    path = request.url.path

    try:
        m = _DATASET_PATH.match(path)
        if m and m.group(1) not in {"upload"}:
            doc = datasets_collection.find_one({"dataset_id": m.group(1)}, {"_id": 0, "owner": 1})
            if _denied(owner, doc):
                return _not_found()
        m = _RUN_PATH.match(path)
        if m:
            doc = automl_runs_collection.find_one({"run_id": m.group(1)}, {"_id": 0, "owner": 1})
            if _denied(owner, doc):
                return _not_found()
    except PyMongoError:
        return JSONResponse({"detail": "MongoDB is not available. Please try again later."}, status_code=503)

    t1, t2 = current_owner.set(owner), current_is_guest.set(is_guest)
    try:
        return await call_next(request)
    finally:
        current_owner.reset(t1)
        current_is_guest.reset(t2)
