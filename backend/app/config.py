import os
import secrets
import warnings
from pathlib import Path

from dotenv import load_dotenv


# Load .env from backend/.env
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)
if not ENV_FILE.is_file():
    # Preserve installations that used the previous project-root location.
    load_dotenv(BASE_DIR.parent / ".env")


MONGODB_URI = os.getenv(
    "MONGODB_URI",
    "mongodb://127.0.0.1:27017"
)

MONGODB_DB_NAME = os.getenv(
    "MONGODB_DB_NAME",
    "automl_studio"
)

STORAGE_DIR = os.getenv(
    "STORAGE_DIR",
    "storage/datasets"
)

MAX_FILE_SIZE_MB = int(
    os.getenv("MAX_FILE_SIZE_MB", "50")
)

MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".xlsx"
}


ALLOWED_CONTENT_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

# Accounts
# Never sign authentication tokens with a publicly known fallback key.
# Local development without .env uses a process-local key; tokens expire on restart.
_configured_auth_secret = os.getenv("AUTH_SECRET", "").strip()
if not _configured_auth_secret or _configured_auth_secret in {"change-this-secret", "change-this-secret-in-backend-dot-env"}:
    AUTH_SECRET = secrets.token_urlsafe(48)
    warnings.warn(
        "AUTH_SECRET is not configured; using a temporary random signing key. "
        "Set a strong AUTH_SECRET in backend/.env for persistent login sessions.",
        RuntimeWarning,
        stacklevel=1,
    )
else:
    AUTH_SECRET = _configured_auth_secret
AUTH_TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", str(7 * 24 * 3600)))
