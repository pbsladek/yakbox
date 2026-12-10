from __future__ import annotations

import json
from pathlib import Path

import pytest

from yakbox._files import sha256_file
from yakbox.audiobook.build import diff_releases, list_releases
from yakbox.audiobook.delivery import publish_export
from yakbox.audiobook.release_export import (
    export_release,
    load_snapshot,
    resolve_release_id,
)
from yakbox.audiobook.release_stats import measure_release, snapshot_statistics
from yakbox.audiobook.shards import verify_shard_manifests
from yakbox.contracts import runtime_metadata
from yakbox.errors import ArtifactError, BuildError, ValidationError


@pytest.fixture
def published(book_workspace: Path) -> Path:
    path = book_workspace / "build/yakbox/release/book/release.json"
    track = path.parent / "mp3/first.mp3"
    track.parent.mkdir(parents=True)
    track.write_bytes(b"archived track")
    path.write_text(
        json.dumps(
            {
                **runtime_metadata("audiobook-release"),
                "release_id": "book",
                "timestamp": "2024-01-01T00:00:00+00:00",
                "target": "default",
                "delivery_mp3s": [
                    {"path": "release/book/mp3/first.mp3", "sha256": sha256_file(track)}
                ],
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("release_id", "other", "Invalid release manifest"),
        ("$schema", "invalid", "Invalid release manifest"),
        ("schema_version", True, "Invalid release manifest"),
        ("timestamp", 42, "Invalid release manifest"),
        ("timestamp", "invalid", "Invalid release date"),
        ("timestamp", "2024-01-01", "Missing release timezone"),
        ("target", False, "Invalid release manifest"),
        ("label", 42, "Invalid release manifest"),
    ],
)
def test_list_refuses_unusable_release_identities(
    published: Path, book_workspace: Path, field: str, value: object, error: str
) -> None:
    raw = json.loads(published.read_bytes())
    raw[field] = value
    published.write_text(json.dumps(raw))
    with pytest.raises(ArtifactError, match=error):
        list_releases(book_workspace / "yakbox.toml", "default")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("delivery_mp3s", [], "no MP3 chapters"),
        ("delivery_mp3s", [None], "Invalid export audio entry"),
        ("delivery_mp3s", [{}], "Invalid export audio path or digest"),
        (
            "delivery_mp3s",
            [{"path": "release/book/mp3/nested/a.mp3", "sha256": "a" * 64}],
            "Invalid or duplicate",
        ),
        (
            "delivery_mp3s",
            [{"path": "release/book/mp3/a.wav", "sha256": "a" * 64}],
            "Invalid or duplicate",
        ),
        (
            "delivery_mp3s",
            [{"path": "release/book/mp3/a.mp3", "sha256": "bad"}],
            "Invalid or duplicate",
        ),
        ("chapters", {}, "Invalid release chapter metadata"),
        ("chapters", [True], "Invalid release chapter metadata"),
        ("chapters", [{"id": "first"}], "Invalid or duplicate"),
        ("book", None, "no archived cover"),
        ("book", {}, "no archived cover"),
        (
            "book",
            {"cover_path": "assets/other.jpg", "cover_sha256": "a" * 64},
            "Invalid archived cover",
        ),
    ],
)
def test_export_validates_recorded_audio_chapters_and_cover_before_delivery(
    published: Path, book_workspace: Path, field: str, value: object, error: str
) -> None:
    raw = json.loads(published.read_bytes())
    raw[field] = value
    published.write_text(json.dumps(raw))
    dest = book_workspace / "delivery"
    with pytest.raises(ArtifactError, match=error):
        export_release(
            book_workspace / "yakbox.toml",
            "book",
            target_name="default",
            destination=dest,
            filename_style="title",
            include_cover=field == "book",
            audio_format="mp3",
        )
    assert not dest.exists()


def test_export_handles_missing_archived_track_and_rejects_unknown_styles(
    published: Path,
    book_workspace: Path,
) -> None:
    manifest = book_workspace / "yakbox.toml"
    dest = book_workspace / "delivery.zip"
    with pytest.raises(ValidationError, match="Unsupported release filename style"):
        export_release(
            manifest,
            "book",
            target_name="default",
            destination=dest,
            audio_format="mp3",
            filename_style="unknown",
        )
    with pytest.raises(ValidationError, match="Unsupported release audio format"):
        export_release(
            manifest,
            "book",
            target_name="default",
            destination=dest,
            audio_format="aac",
        )
    (published.parent / "mp3/first.mp3").unlink()
    with pytest.raises(ArtifactError, match="missing or empty"):
        export_release(
            manifest,
            "book",
            target_name="default",
            destination=dest,
            audio_format="mp3",
            archive=True,
        )
    assert not dest.exists()
    with pytest.raises(ArtifactError, match="outside managed build output"):
        export_release(
            manifest,
            "book",
            target_name="default",
            destination=published.parent / "export",
            audio_format="mp3",
        )


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({}, "must be an array"),
        (["bad"], "entry is invalid"),
        ([{}], "entry is incomplete"),
    ],
)
def test_diff_rejects_malformed_artifact_inventory(
    published: Path, entries: object, message: str
) -> None:
    right = published.with_name("other.json")
    right.write_text(json.dumps({"release_id": "other", "master_wavs": entries}))
    with pytest.raises(ArtifactError, match=message):
        diff_releases(published, right)
    right.write_bytes(b"\xff")
    with pytest.raises(ArtifactError, match="Cannot read release manifest"):
        diff_releases(published, right)


def test_snapshot_resolution_rejects_wrong_release_or_target(
    published: Path, book_workspace: Path
) -> None:
    output = published.parents[2]
    with pytest.raises(ValidationError, match="single directory name"):
        load_snapshot(output, "default", "")
    with pytest.raises(ArtifactError, match="requested snapshot"):
        load_snapshot(output, "demo", "book")
    (published.parent.parent / "alias").symlink_to(published.parent)
    with pytest.raises(ArtifactError, match="requested ID"):
        load_snapshot(output, "default", "alias")
    published.unlink()
    with pytest.raises(ArtifactError, match="No published releases"):
        resolve_release_id(book_workspace / "yakbox.toml", "default", "latest")


def test_publish_failure_leaves_destination_available_for_retry(tmp_path: Path) -> None:
    destination = tmp_path / "delivery"
    with pytest.raises(FileNotFoundError):
        publish_export(tmp_path / "missing-staging", destination)
    assert not destination.exists()


@pytest.mark.parametrize("duration", [True, -1, float("nan"), 10**400])
def test_statistics_retain_known_counts_when_duration_is_invalid(
    tmp_path: Path, duration: object
) -> None:
    stats = snapshot_statistics(
        {
            "statistics": {
                "chapter_count": 2,
                "duration_seconds": duration,
                "wav_bytes": 25,
            }
        },
        tmp_path,
        tmp_path / "release",
    )
    assert stats.to_dict() == {
        "chapter_count": 2,
        "duration_seconds": None,
        "wav_bytes": 25,
        "mp3_bytes": None,
    }


@pytest.mark.parametrize(
    "entries",
    [None, [None], [{"path": "absent"}], [{"path": "release/wav/absent.wav"}]],
)
def test_legacy_statistics_preserve_chapter_count_with_missing_media(
    tmp_path: Path, entries: object
) -> None:
    stats = snapshot_statistics(
        {"chapters": [{}, {}], "master_wavs": entries}, tmp_path, tmp_path / "release"
    )
    assert stats.to_dict() == {
        "chapter_count": 2,
        "duration_seconds": None,
        "wav_bytes": None,
        "mp3_bytes": None,
    }


def test_legacy_statistics_measure_size_of_unreadable_master(tmp_path: Path) -> None:
    snapshot = tmp_path / "release"
    wav = snapshot / "wav/first.wav"
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"unreadable")
    stats = snapshot_statistics(
        {"master_wavs": [{"path": "release/wav/first.wav"}]}, tmp_path, snapshot
    )
    assert stats.duration_seconds is None
    assert stats.chapter_count == 1
    assert stats.wav_bytes == wav.stat().st_size
    assert measure_release(1, (wav,), (tmp_path / "missing",)).mp3_bytes is None


def test_shard_verification_detects_incomplete_artifacts_and_metadata(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "shard.json"
    raw = {
        "schema_version": 1,
        "index": 1,
        "count": 1,
        "node_ids": ["first"],
        "artifact_paths": ["first.wav"],
        "target": "default",
        "plan_fingerprint": "a" * 64,
    }
    manifest.write_text(json.dumps(raw))
    artifact = tmp_path / "first.wav"
    meta = tmp_path / "first.wav.artifact.json"
    artifact.write_bytes(b"complete")
    with pytest.raises(BuildError, match="artifact is incomplete"):
        verify_shard_manifests((manifest,), root=tmp_path)
    for content in (b"broken", b"\xff", b"[]"):
        meta.write_bytes(content)
        with pytest.raises(BuildError, match="Invalid artifact manifest"):
            verify_shard_manifests((manifest,), root=tmp_path)
    meta.write_text('{"sha256":"old"}')
    with pytest.raises(BuildError, match="digest mismatch"):
        verify_shard_manifests((manifest,), root=tmp_path)
    meta.write_text(json.dumps({"sha256": sha256_file(artifact)}))
    assert verify_shard_manifests((manifest,), root=tmp_path)[0].artifact_paths == (
        artifact,
    )
    with pytest.raises(BuildError, match="incomplete"):
        verify_shard_manifests((manifest, manifest), root=tmp_path)


@pytest.mark.parametrize(
    ("changed", "error"),
    [
        ({"schema_version": 2}, "Unsupported shard"),
        ({"node_ids": None}, "Invalid shard"),
        ({"artifact_paths": {}}, "Invalid shard"),
        ({"count": True}, "must be an integer"),
        ({"count": 2}, "incomplete"),
        ({"node_ids": ["a", "a"]}, "duplicate nodes"),
    ],
)
def test_shard_verifier_rejects_damaged_assignments(
    tmp_path: Path, changed: dict[str, object], error: str
) -> None:
    manifest = tmp_path / "shard.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "index": 1,
                "count": 1,
                "node_ids": [],
                "artifact_paths": [],
                **changed,
            }
        )
    )
    with pytest.raises(BuildError, match=error):
        verify_shard_manifests((manifest,), root=tmp_path)


def test_missing_or_malformed_shard_sets_report_build_errors(tmp_path: Path) -> None:
    with pytest.raises(BuildError, match="No shard manifests"):
        verify_shard_manifests((), root=tmp_path)
    manifest = tmp_path / "shard.json"
    for content in (b"{", b"\xff"):
        manifest.write_bytes(content)
        with pytest.raises(BuildError, match="Cannot read shard manifest"):
            verify_shard_manifests((manifest,), root=tmp_path)
