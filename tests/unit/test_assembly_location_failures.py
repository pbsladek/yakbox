from __future__ import annotations

import json
from pathlib import Path

import pytest

from yakbox._files import sha256_file
from yakbox.audiobook.assembly_manifest import (
    assembly_manifest_path,
    locate_assembly_time,
    refresh_reused_sources,
)
from yakbox.contracts import runtime_metadata
from yakbox.errors import ArtifactError, ValidationError


@pytest.fixture
def timeline(tmp_path: Path) -> Path:
    raw = tmp_path / "chapter.wav"
    raw.write_bytes(b"chapter")
    path = assembly_manifest_path(tmp_path, target="default", chapter_id="one")
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                **runtime_metadata("audiobook-assembly"),
                "sample_rate": 100,
                "total_frames": 100,
                "raw_audio": raw.name,
                "raw_sha256": sha256_file(raw),
                "synthesis_fingerprint": "plan",
                "chunks": [
                    {"index": 1, "start_frame": 10, "end_frame": 30},
                    {"index": 2, "start_frame": 50, "end_frame": 95},
                ],
            }
        )
    )
    return path


@pytest.mark.parametrize(("time", "chunk"), [(0, 1), (0.35, 1), (0.46, 2), (0.99, 2)])
def test_pauses_locate_nearest_spoken_chunk(
    timeline: Path, tmp_path: Path, time: float, chunk: int
) -> None:
    result = locate_assembly_time(
        tmp_path,
        target="default",
        chapter_id="one",
        at_seconds=time,
        master=tmp_path / "chapter.wav",
    )
    assert result["chunk"] == json.loads(timeline.read_bytes())["chunks"][chunk - 1]
    assert result["affected_join_indices"] == [0]


@pytest.mark.parametrize(
    ("time", "message"),
    [
        (float("nan"), "finite"),
        (-1, "nonnegative"),
        (1e308, "too large"),
        (1.0, "outside"),
    ],
)
@pytest.mark.usefixtures("timeline")
def test_location_rejects_out_of_range_offsets(
    tmp_path: Path, time: float, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        locate_assembly_time(
            tmp_path, target="default", chapter_id="one", at_seconds=time
        )


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("$schema", "wrong", "Unsupported assembly manifest"),
        ("sample_rate", "bad", "timeline is invalid"),
        ("chunks", None, "timeline is invalid"),
        ("chunks", [], "contains no chunks"),
        ("chunks", [{"index": 1}], "start_frame"),
        ("total_frames", "bad", "total_frames"),
    ],
)
def test_corrupt_timeline_reports_diagnostic_error(
    timeline: Path, tmp_path: Path, field: str, value: object, error: str
) -> None:
    raw = json.loads(timeline.read_bytes())
    raw[field] = value
    timeline.write_text(json.dumps(raw))
    with pytest.raises(ValidationError, match=error):
        locate_assembly_time(
            tmp_path, target="default", chapter_id="one", at_seconds=0.1
        )


@pytest.mark.parametrize(
    "insertions",
    [None, [None], [{"frames": 10, "raw_frame": -1}], [{"frames": 0, "raw_frame": 10}]],
)
def test_master_location_validates_insertions(
    timeline: Path, tmp_path: Path, insertions: object
) -> None:
    raw = json.loads(timeline.read_bytes())
    master = tmp_path / "master.wav"
    master.write_bytes(b"master")
    raw["master_timing"] = {"sha256": sha256_file(master), "insertions": insertions}
    timeline.write_text(json.dumps(raw))
    with pytest.raises(ValidationError, match="Invalid master insertion timeline"):
        locate_assembly_time(
            tmp_path, target="default", chapter_id="one", at_seconds=0.1, master=master
        )


def test_timestamp_before_first_cue_keeps_raw_offset(
    timeline: Path, tmp_path: Path
) -> None:
    raw = json.loads(timeline.read_bytes())
    master = tmp_path / "master.wav"
    master.write_bytes(b"master")
    raw["master_timing"] = {
        "sha256": sha256_file(master),
        "insertions": [{"frames": 50, "raw_frame": 70}],
    }
    timeline.write_text(json.dumps(raw))
    result = locate_assembly_time(
        tmp_path, target="default", chapter_id="one", at_seconds=0.25, master=master
    )
    assert result["at_frame"] == 25


def test_reusing_synthesis_preserves_unrelated_or_unreadable_timeline(
    timeline: Path, tmp_path: Path
) -> None:
    original = timeline.read_bytes()
    for content in [original, b"{"]:
        timeline.write_bytes(content)
        refresh_reused_sources(
            timeline,
            workspace=tmp_path,
            raw_digest="different",
            fingerprint="plan",
            sources=(),
        )
        assert timeline.read_bytes() == content
    with pytest.raises(ValidationError, match="Cannot read assembly manifest"):
        locate_assembly_time(tmp_path, target="default", chapter_id="one", at_seconds=0)
    with pytest.raises(ValidationError, match="Invalid assembly timeline"):
        assembly_manifest_path(tmp_path, target="default", chapter_id="")


def test_reusing_timeline_requires_source_for_each_chunk(
    timeline: Path, tmp_path: Path
) -> None:
    raw = json.loads(timeline.read_bytes())
    with pytest.raises(ArtifactError, match="does not match"):
        refresh_reused_sources(
            timeline,
            workspace=tmp_path,
            raw_digest=raw["raw_sha256"],
            fingerprint="plan",
            sources=(),
        )
