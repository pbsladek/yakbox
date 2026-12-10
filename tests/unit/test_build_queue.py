from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from yakbox.audiobook.build_queue import BuildQueue, QueueJob, read_queue
from yakbox.errors import ValidationError


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", True),
        ("schema_version", 1.5),
        ("timestamp", "yesterday"),
        ("timestamp", "2026-02-01X00:00:00Z"),
        ("timestamp", "2026-03-01T00:00:00+24:00"),
        ("timestamp", "2026-02-30T00:00:00Z"),
        ("yakbox_version", None),
        ("paused", 0),
        ("jobs", {}),
    ],
)
def test_reader_rejects_invalid_queue_metadata(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({**BuildQueue().to_dict(), field: value}))
    with pytest.raises(ValidationError):
        read_queue(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("plan_fingerprint", "invalid"),
        ("completed_chapters", ["opening", "opening"]),
        ("completed_chapters", [{}]),
        ("status", "unrecognized"),
        ("extra", True),
    ],
)
def test_reader_rejects_invalid_job_checkpoints(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "queue.json"
    job = asdict(QueueJob("job", "/book/yakbox.toml", "default", None))
    queue = BuildQueue().to_dict()
    path.write_text(json.dumps({**queue, "jobs": [{**job, field: value}]}))
    with pytest.raises(ValidationError):
        read_queue(path)
