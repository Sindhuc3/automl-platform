from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.auth import service
from app.auth.context import current_owner, current_is_guest

router = APIRouter(prefix="/api/auth", tags=["Accounts"])


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)
    guest_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class RegistrationRequest(LoginRequest):
    name: str = Field(default="", max_length=200)


def _validated_guest_claim(guest_id: str | None, http_request: Request) -> str | None:
    """A guest namespace may only be claimed by its current bearer.

    The JSON field alone must not authorize ownership transfer. The existing
    X-Guest-Id header acts as the guest session credential.
    """
    if guest_id is None:
        return None
    active_guest = http_request.headers.get("x-guest-id")
    if active_guest != guest_id or current_owner.get() != f"guest:{guest_id}":
        raise HTTPException(status_code=403, detail="Guest session does not match the request.")
    return guest_id


@router.post("/register")
def register(request: RegistrationRequest, http_request: Request):
    try:
        return service.register(request.name, request.email, request.password, _validated_guest_claim(request.guest_id, http_request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/login")
def login(request: LoginRequest, http_request: Request):
    try:
        return service.login(request.email, request.password, _validated_guest_claim(request.guest_id, http_request))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


@router.get("/me")
def me():
    owner = current_owner.get()
    if owner and owner.startswith("user:"):
        user = service.get_user(owner.split(":", 1)[1])
        if user:
            return {"authenticated": True, "user": user}
    return {"authenticated": False, "user": None,
            "limits": {"max_datasets": service.GUEST_MAX_DATASETS, "max_runs": service.GUEST_MAX_RUNS}}
