from __future__ import annotations

import errno
import json
import os
from dataclasses import replace
from pathlib import Path
from types import TracebackType

import pytest
from jsonschema import Draft202012Validator
from jsonschema import ValidationError as SchemaViolation

from yakbox._files import atomic_write_bytes, sha256_file
from yakbox.audiobook.artifacts import (
    ArtifactKind,
    ArtifactRecord,
    inventory_artifacts,
    load_artifact_record,
    repair_artifact_metadata,
    verify_artifact,
    write_artifact_record,
)
from yakbox.errors import ArtifactError
from yakbox.schemas import load_schema


class _DiskFullStream:
    def __init__(self, descriptor: int) -> None:
        self.descriptor = descriptor

    def __enter__(self) -> _DiskFullStream:
        return self

    def __exit__(
        self,
        _exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        os.close(self.descriptor)

    def write(self, _data: bytes) -> int:
        raise OSError(errno.ENOSPC, "simulated disk full")

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self.descriptor


def test_atomic_write_disk_exhaustion_removes_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "audio.wav"

    def disk_full(
        descriptor: int,
        *_args: object,
        **_kwargs: object,
    ) -> _DiskFullStream:
        return _DiskFullStream(descriptor)

    monkeypatch.setattr("yakbox._files.os.fdopen", disk_full)

    with pytest.raises(OSError) as raised:
        atomic_write_bytes(destination, b"audio")

    assert raised.value.errno == errno.ENOSPC
    assert not destination.exists()
    assert not tuple(tmp_path.glob("*.part"))


def _record(root: Path, name: str, *, artifact_id: str) -> ArtifactRecord:
    path = root / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(name.encode())
    record = ArtifactRecord(
        schema_version=1,
        id=artifact_id,
        kind=ArtifactKind.RAW,
        path=path.resolve(),
        sha256=sha256_file(path),
        size=path.stat().st_size,
        fingerprint="fixture",
        target="default",
        run_id="run",
        protected=False,
        media_type="audio/wav",
    )
    write_artifact_record(record, root=root)
    return record


def test_inventory_rejects_absolute_or_escaping_manifest_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "build"
    record = _record(root, "one.wav", artifact_id="one")
    metadata = record.path.with_suffix(".wav.artifact.json")
    raw = json.loads(metadata.read_text(encoding="utf-8"))
    raw["path"] = str(tmp_path.parent / "outside.wav")
    metadata.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ArtifactError, match="must be relative"):
        inventory_artifacts(root)


def test_inventory_rejects_duplicate_ids_and_media_kind_conflicts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "build"
    _record(root, "one.wav", artifact_id="same")
    second = _record(root, "two.wav", artifact_id="same")
    with pytest.raises(ArtifactError, match="Duplicate artifact"):
        inventory_artifacts(root)

    second_metadata = second.path.with_suffix(".wav.artifact.json")
    raw = json.loads(second_metadata.read_text(encoding="utf-8"))
    raw["id"] = "two"
    raw["media_type"] = "audio/mpeg"
    second_metadata.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ArtifactError, match="media type conflicts"):
        inventory_artifacts(root)


def test_verify_artifact_checks_size_and_digest(tmp_path: Path) -> None:
    record = _record(tmp_path / "build", "one.wav", artifact_id="one")
    assert verify_artifact(record) == (True, None)

    record.path.write_bytes(b"changed")
    valid, error = verify_artifact(record)
    assert not valid
    assert error in {"size differs from manifest", "digest differs from manifest"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", 7),
        ("size", "7"),
        ("size", 7.5),
        ("protected", "false"),
        ("dependencies", "dependency"),
        ("logical_voices", {"narrator": True}),
        ("logical_voice", 1),
        ("master_sha256", 1),
        ("schema_version", True),
    ],
)
def test_artifact_reader_rejects_wrong_field_types(
    tmp_path: Path, field: str, value: object
) -> None:
    record = _record(tmp_path, "one.wav", artifact_id="one")
    metadata = record.path.with_suffix(".wav.artifact.json")
    document = json.loads(metadata.read_bytes())
    document[field] = value
    metadata.write_text(json.dumps(document))
    with pytest.raises(SchemaViolation):
        Draft202012Validator(load_schema("audiobook-artifact")).validate(document)
    with pytest.raises(
        ArtifactError, match=r"(?:Unsupported|Invalid) artifact manifest"
    ):
        load_artifact_record(metadata, root=tmp_path)


def test_verifying_artifact_removed_during_hash_reports_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record(tmp_path, "one.wav", artifact_id="one")

    def remove_before_hash(path: Path) -> str:
        path.unlink()
        return sha256_file(path)

    monkeypatch.setattr("yakbox.audiobook.artifacts.sha256_file", remove_before_hash)
    assert verify_artifact(record) == (False, "file is missing")


def test_repair_metadata_explicitly_accepts_valid_current_json(
    tmp_path: Path,
) -> None:
    root = tmp_path / "build"
    path = root / "reports" / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"version": 1}', encoding="utf-8")
    record = ArtifactRecord(
        schema_version=1,
        id="report",
        kind=ArtifactKind.REPORT,
        path=path.resolve(),
        sha256=sha256_file(path),
        size=path.stat().st_size,
        fingerprint="fixture",
        target="default",
        run_id="run",
        protected=False,
        media_type="application/json",
    )
    write_artifact_record(record, root=root)
    path.write_text('{"version": 2}', encoding="utf-8")

    repaired = repair_artifact_metadata(record, root=root)

    assert repaired.sha256 == sha256_file(path)
    assert repaired.size == path.stat().st_size
    assert verify_artifact(repaired) == (True, None)

    path.write_text("{", encoding="utf-8")
    with pytest.raises(ArtifactError, match="malformed JSON"):
        repair_artifact_metadata(repaired, root=root)


def test_repair_refuses_replaced_or_removed_sidecar(tmp_path: Path) -> None:
    old = _record(tmp_path, "chapter.wav", artifact_id="one")
    newer = replace(old, run_id="later", fingerprint="new-inputs")
    sidecar = write_artifact_record(newer, root=tmp_path)
    before = sidecar.read_bytes()

    with pytest.raises(ArtifactError, match="changed since verification"):
        repair_artifact_metadata(old, root=tmp_path)
    assert sidecar.read_bytes() == before

    sidecar.unlink()
    with pytest.raises(ArtifactError, match="Cannot recheck"):
        repair_artifact_metadata(old, root=tmp_path)
    assert not sidecar.exists()


def test_master_digest_is_optional_but_must_be_sha256(tmp_path: Path) -> None:
    record = _record(tmp_path, "one.wav", artifact_id="one")
    metadata = record.path.with_suffix(".wav.artifact.json")
    document = json.loads(metadata.read_bytes())
    del document["master_sha256"]
    metadata.write_text(json.dumps(document))
    assert load_artifact_record(metadata, root=tmp_path).master_sha256 is None
    document["master_sha256"] = "invalid"
    metadata.write_text(json.dumps(document))
    with pytest.raises(SchemaViolation):
        Draft202012Validator(load_schema("audiobook-artifact")).validate(document)
    with pytest.raises(ArtifactError, match="master digest"):
        load_artifact_record(metadata, root=tmp_path)
