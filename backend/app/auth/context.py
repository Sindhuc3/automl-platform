"""Per-request caller identity (set by the identity middleware)."""
from contextvars import ContextVar

current_owner: ContextVar = ContextVar("current_owner", default=None)   # "user:<id>" | "guest:<id>" | None
current_is_guest: ContextVar = ContextVar("current_is_guest", default=True)
