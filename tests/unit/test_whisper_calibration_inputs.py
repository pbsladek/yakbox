from __future__ import annotations

import tracemalloc
from pathlib import Path

import pytest

from yakbox.errors import ValidationError
from yakbox.whisper_calibration import (
    DEFAULT_CALIBRATION_CORPUS,
    calibrate_frozen_corpus,
)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"\xff", "Cannot parse"),
        (b"schema_version=2\ncases=[]", "schema_version"),
        (b"schema_version=1\ncases=[]", "at least one case"),
        (b"schema_version=1\ncases=[2]", "TOML tables"),
        (b"schema_version=1\n[[cases]]\nid=42", "id must be a string"),
    ],
)
def test_invalid_corpus_releases_owned_memory_tracer(
    tmp_path: Path, content: bytes, message: str
) -> None:
    path = tmp_path / "fixture.toml"
    path.write_bytes(content)
    initial = tracemalloc.is_tracing()
    with pytest.raises(ValidationError, match=message):
        calibrate_frozen_corpus(path)
    assert tracemalloc.is_tracing() is initial


def test_calibration_preserves_caller_owned_memory_tracer() -> None:
    tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        report = calibrate_frozen_corpus()
        assert tracemalloc.is_tracing()
        assert report["false_accepts"] == 0
    finally:
        if not tracing:
            tracemalloc.stop()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("word_starts", "'unexpected'", "must be an array"),
        ("word_ends", "[]", "inconsistent words"),
        ("confidence", "false", "must be numeric"),
        ("expected_accept", "1", "must be boolean"),
    ],
)
def test_frozen_case_requires_consistent_typed_evidence(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    lines = DEFAULT_CALIBRATION_CORPUS.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(field + " ="))
    lines[index] = f"{field} = {value}"
    path = tmp_path / "corpus.toml"
    path.write_text("\n".join(lines))
    with pytest.raises(ValidationError, match=message):
        calibrate_frozen_corpus(path)
