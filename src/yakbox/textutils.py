"""Batch input conventions for local synthesis."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO, cast

from yakbox.errors import ValidationError
from yakbox.yaml_config import iter_yaml_documents


@dataclass(frozen=True, slots=True)
class BatchRow:
    """Normalized local batch-input row with validation state."""

    index: int
    text: str
    row_id: str | None = None
    voice_uuid: str | None = None
    title: str | None = None
    output: str | None = None
    validation_error: str | None = None
    profile: str | None = None
    seed: int | None = None


def read_batch_rows(path: Path) -> tuple[BatchRow, ...]:
    return tuple(iter_batch_rows(path))


def iter_batch_rows(path: Path) -> Iterator[BatchRow]:
    suffix = path.suffix.casefold()
    if suffix not in {".txt", ".csv", ".yaml", ".yml"}:
        raise ValidationError("Batch input must use .txt, .csv, .yaml, or .yml")
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if suffix == ".txt":
                yield from (
                    BatchRow(index=line_number, text=line.strip())
                    for line_number, line in enumerate(stream, 1)
                    if line.strip()
                )
            elif suffix == ".csv":
                yield from _iter_csv(stream)
            else:
                yield from _iter_yaml(stream)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ValidationError(f"Cannot read batch input {path}") from error


def _iter_csv(stream: TextIO) -> Iterator[BatchRow]:
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames is None or "text" not in reader.fieldnames:
        raise ValidationError("CSV batch input requires a text header")
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValidationError("CSV batch input contains duplicate headers")
    allowed = {"text", "id", "voice_uuid", "title", "output", "profile", "seed"}
    unknown = set(reader.fieldnames) - allowed
    if unknown:
        raise ValidationError(f"Unknown CSV columns: {', '.join(sorted(unknown))}")
    for index, item in enumerate(reader, 2):
        if None in item:
            yield BatchRow(index=index, text="", validation_error="extra columns")
            continue
        seed, error = _row_seed(_none((item.get("seed") or "").strip()))
        yield BatchRow(
            index=index,
            seed=seed,
            validation_error=error,
            text=(item.get("text") or "").strip(),
            row_id=_none(item.get("id")),
            voice_uuid=_none(item.get("voice_uuid")),
            title=_none(item.get("title")),
            output=_none(item.get("output")),
            profile=_none(item.get("profile")),
        )


def _iter_yaml(stream: TextIO) -> Iterator[BatchRow]:
    index = 0
    for document in iter_yaml_documents(stream, description="YAML batch input"):
        values = document if isinstance(document, list) else [document]
        for value in values:
            index += 1
            yield _structured_batch_row(value, index)


def _structured_batch_row(value: object, index: int) -> BatchRow:
    if not isinstance(value, dict):
        return BatchRow(
            index=index,
            text="",
            validation_error="record must be a mapping",
        )
    item = cast(dict[object, object], value)
    allowed = {"text", "id", "voice_uuid", "title", "output", "profile", "seed"}
    unknown = set(item) - allowed
    if unknown:
        names = ", ".join(sorted((str(key) for key in unknown), key=str.casefold))
        return BatchRow(
            index=index,
            text="",
            validation_error=f"unknown keys: {names}",
        )
    text = item.get("text", "")
    if not isinstance(text, str):
        return BatchRow(index=index, text="", validation_error="text must be a string")
    for key in ("id", "voice_uuid", "title", "output", "profile"):
        value = item.get(key)
        if value is not None and not isinstance(value, str):
            return BatchRow(
                index=index, text="", validation_error=f"{key} must be a string"
            )
    seed, error = _row_seed(item.get("seed"))
    return BatchRow(
        index=index,
        seed=seed,
        validation_error=error,
        text=text.strip(),
        row_id=_value(item.get("id")),
        voice_uuid=_value(item.get("voice_uuid")),
        title=_value(item.get("title")),
        output=_value(item.get("output")),
        profile=_value(item.get("profile")),
    )


_MAX_SEED_DIGITS = 10


def _row_seed(value: object) -> tuple[int | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, str):
        value = value.strip()
        if value.isascii() and value.isdecimal() and len(value) <= _MAX_SEED_DIGITS:
            value = int(value)
    if type(value) is int and 0 <= value <= 2**32 - 1:
        return value, None
    return None, "seed must be an integer from 0 to 4294967295"


def _none(value: str | None) -> str | None:
    return value if value else None


def _value(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def validate_batch_rows(rows: tuple[BatchRow, ...]) -> None:
    """Reject unusable records before a local batch starts writing audio."""
    if not rows:
        raise ValidationError("Batch input contains no speech records")
    for row in rows:
        if row.validation_error or not row.text:
            reason = row.validation_error or "text must be non-empty"
            raise ValidationError(f"Invalid batch record {row.index}: {reason}")
