from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Literal, TypedDict, TypeGuard

from yakbox import __version__

SCHEMA_BASE = "https://yakbox.dev/schemas"


RuntimeMetadata = TypedDict(
    "RuntimeMetadata",
    {
        "$schema": str,
        "schema_version": Literal[1],
        "yakbox_version": str,
        "timestamp": str,
    },
)


def is_string_dict(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def schema_uri(name: str) -> str:
    """Return the stable absolute identifier for a packaged JSON schema."""
    return f"{SCHEMA_BASE}/{name}-v1.schema.json"


def is_schema_version(value: object, expected: int = 1) -> TypeGuard[int]:
    return type(value) is int and value == expected


_RFC3339 = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def is_timestamp(value: object, *, require_utc: bool = True) -> TypeGuard[str]:
    if not isinstance(value, str) or not _RFC3339.fullmatch(value):
        return False
    try:
        parsed = datetime.fromisoformat(value.upper())
    except ValueError:
        return False
    return not require_utc or parsed.utcoffset() == timedelta(0)


def utc_timestamp() -> str:
    """Return an RFC 3339-compatible UTC timestamp."""
    return datetime.now(UTC).isoformat()


def runtime_metadata(name: str, *, timestamp: str | None = None) -> RuntimeMetadata:
    """Metadata required on every generated, machine-readable document."""
    return {
        "$schema": schema_uri(name),
        "schema_version": 1,
        "yakbox_version": __version__,
        "timestamp": timestamp or utc_timestamp(),
    }
