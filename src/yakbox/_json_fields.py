"""Read JSON values at persisted and IPC contract boundaries."""

from collections.abc import Sequence

from yakbox.contracts import is_string_dict


def mapping(value: object) -> dict[str, object]:
    if not is_string_dict(value):
        raise TypeError("Expected a JSON object")
    return value


def array(value: object) -> Sequence[object]:
    if not isinstance(value, list):
        raise TypeError("Expected a JSON array")
    return value


def text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a JSON string")
    return value


def strings(value: object) -> tuple[str, ...]:
    return tuple(text(item) for item in array(value))


def number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Expected a JSON number")
    return float(value)


def optional_number(value: object) -> float | None:
    return None if value is None else number(value)


def optional_bool(value: object) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise TypeError("Expected a boolean or null")
    return value
