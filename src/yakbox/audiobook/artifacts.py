from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import cast

from yakbox._files import atomic_write_json, safe_child, sha256_file
from yakbox.audio import inspect_audio
from yakbox.audiobook.journal import OUTPUT_LOCK_NAME, output_lock
from yakbox.contracts import is_schema_version, runtime_metadata, schema_uri
from yakbox.errors import ArtifactError

SHA256_HEX_LENGTH = 64


class ArtifactKind(StrEnum):
    RAW = "raw"
    MASTER = "master"
    DELIVERY = "delivery"
    REPORT = "report"
    AUDITION = "audition"
    PREVIEW = "preview"
    RELEASE = "release"


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Immutable identity, provenance, and integrity metadata for one artifact."""

    schema_version: int
    id: str
    kind: ArtifactKind
    path: Path
    sha256: str
    size: int
    fingerprint: str
    target: str
    run_id: str
    protected: bool
    dependencies: tuple[str, ...] = ()
    media_type: str | None = None
    logical_voice: str | None = None
    logical_voices: tuple[str, ...] = ()
    reference_audio_sha256: str | None = None
    reference_rights_basis: str | None = None
    watermark_disclosure: str | None = None
    master_sha256: str | None = None

    def to_dict(self, *, root: Path) -> dict[str, object]:
        """Serialize artifact identity relative to its managed root."""
        value = asdict(self, dict_factory=dict[str, object])
        value.update(runtime_metadata("audiobook-artifact"))
        value["kind"] = self.kind.value
        value["path"] = self.path.resolve().relative_to(root.resolve()).as_posix()
        value["dependencies"] = list(self.dependencies)
        value["logical_voices"] = list(self.logical_voices)
        return value


@dataclass(frozen=True, slots=True)
class InventoryReport:
    """Managed and unknown files discovered beneath an artifact root."""

    root: Path
    records: tuple[ArtifactRecord, ...]
    unknown_files: tuple[Path, ...]
    total_bytes: int
    managed_bytes: int

    def to_dict(self, *, workspace: Path) -> dict[str, object]:
        """Serialize inventory totals and records relative to a workspace."""
        return {
            **runtime_metadata("audiobook-inventory"),
            "root": str(self.root),
            "artifacts": [record.to_dict(root=workspace) for record in self.records],
            "unknown_files": [str(path) for path in self.unknown_files],
            "total_bytes": self.total_bytes,
            "managed_bytes": self.managed_bytes,
        }


def artifact_metadata_path(audio_or_report: Path) -> Path:
    return audio_or_report.with_suffix(f"{audio_or_report.suffix}.artifact.json")


def write_artifact_record(record: ArtifactRecord, *, root: Path) -> Path:
    metadata_path = artifact_metadata_path(record.path)
    atomic_write_json(metadata_path, record.to_dict(root=root))
    return metadata_path


def load_artifact_record(path: Path, *, root: Path) -> ArtifactRecord:
    try:
        decoded: object = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(decoded, dict)
            or decoded.get("$schema") != schema_uri("audiobook-artifact")
            or not is_schema_version(decoded.get("schema_version"))
        ):
            raise ArtifactError(f"Unsupported artifact manifest {path}")
        raw = cast(dict[str, object], decoded)
        relative = Path(_required_text(raw, "path"))
        if relative.is_absolute():
            raise ArtifactError(f"Artifact path must be relative: {path}")
        artifact_path = safe_child(root, root / relative)
        size, protected = raw.get("size"), raw.get("protected")
        if type(size) is not int or not isinstance(protected, bool):
            raise ValueError("invalid size or protection flag")
        record = ArtifactRecord(
            schema_version=1,
            id=_required_text(raw, "id"),
            kind=ArtifactKind(_required_text(raw, "kind")),
            path=artifact_path,
            sha256=_required_text(raw, "sha256"),
            size=size,
            fingerprint=_required_text(raw, "fingerprint"),
            target=_required_text(raw, "target"),
            run_id=_required_text(raw, "run_id"),
            protected=protected,
            dependencies=_string_list(raw, "dependencies"),
            master_sha256=_optional_text(raw, "master_sha256"),
            media_type=_optional_text(raw, "media_type"),
            logical_voice=_optional_text(raw, "logical_voice"),
            logical_voices=_string_list(raw, "logical_voices"),
            reference_audio_sha256=_optional_text(raw, "reference_audio_sha256"),
            reference_rights_basis=_optional_text(raw, "reference_rights_basis"),
            watermark_disclosure=_optional_text(raw, "watermark_disclosure"),
        )
        _validate_record_fields(record, path)
        return record
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"Invalid artifact manifest {path}") from error


def _required_text(raw: dict[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise ValueError(f"invalid {key}")
    return value


def _optional_text(raw: dict[str, object], key: str) -> str | None:
    return None if raw.get(key) is None else _required_text(raw, key)


def _string_list(raw: dict[str, object], key: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"invalid {key}")
    return tuple(cast(list[str], value))


def verify_artifact(record: ArtifactRecord) -> tuple[bool, str | None]:
    try:
        if not record.path.is_file():
            return False, "file is missing"
        if record.path.stat().st_size != record.size:
            return False, "size differs from manifest"
        if sha256_file(record.path) != record.sha256:
            return False, "digest differs from manifest"
    except FileNotFoundError:
        return False, "file is missing"
    return True, None


def repair_artifact_metadata(
    record: ArtifactRecord,
    *,
    root: Path,
) -> ArtifactRecord:
    """Explicitly accept current artifact bytes and refresh digest metadata."""
    with output_lock(root):
        path = safe_child(root, record.path)
        try:
            current = load_artifact_record(
                safe_child(root, artifact_metadata_path(path)), root=root
            )
        except OSError as error:
            raise ArtifactError(
                f"Cannot recheck artifact metadata for {path}"
            ) from error
        if current != replace(record, path=path):
            raise ArtifactError(f"Artifact metadata changed since verification: {path}")
        return _repair_artifact_metadata(current, root=root)


def _repair_artifact_metadata(record: ArtifactRecord, *, root: Path) -> ArtifactRecord:
    if not record.path.is_file() or record.path.stat().st_size == 0:
        raise ArtifactError(f"Cannot repair missing or empty artifact: {record.path}")
    if record.media_type == "application/json":
        try:
            json.loads(record.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ArtifactError(
                f"Cannot repair malformed JSON artifact: {record.path}"
            ) from error
    elif record.media_type and record.media_type.startswith("audio/"):
        inspection = inspect_audio(record.path)
        if not inspection.valid:
            raise ArtifactError(
                f"Cannot repair invalid audio artifact {record.path}: "
                + "; ".join(inspection.issues)
            )
    repaired = replace(
        record,
        sha256=sha256_file(record.path),
        size=record.path.stat().st_size,
    )
    write_artifact_record(repaired, root=root)
    return repaired


def inventory_artifacts(root: Path) -> InventoryReport:
    """Inventory managed artifact sidecars and unknown files beneath a root."""
    root = root.resolve()
    records: list[ArtifactRecord] = []
    artifact_ids: set[str] = set()
    metadata_paths = set(root.rglob("*.artifact.json")) if root.exists() else set()
    managed: set[Path] = set(metadata_paths)
    for metadata_path in sorted(metadata_paths):
        record = load_artifact_record(metadata_path, root=root)
        if record.id in artifact_ids:
            raise ArtifactError(f"Duplicate artifact identity: {record.id}")
        records.append(record)
        artifact_ids.add(record.id)
        managed.add(record.path)
    files = (
        {path for path in root.rglob("*") if path.is_file()} if root.exists() else set()
    )
    files.discard(root / OUTPUT_LOCK_NAME)
    unknown = tuple(sorted(files - managed))
    return InventoryReport(
        root=root,
        records=tuple(records),
        unknown_files=unknown,
        total_bytes=sum(path.stat().st_size for path in files),
        managed_bytes=sum(record.size for record in records if record.path.exists()),
    )


def _validate_record_fields(record: ArtifactRecord, metadata_path: Path) -> None:
    if not record.id or not record.target or not record.run_id:
        raise ArtifactError(f"Artifact identity is incomplete: {metadata_path}")
    if record.master_sha256 is not None and not _valid_digest(record.master_sha256):
        raise ArtifactError(f"Artifact master digest is invalid: {metadata_path}")
    if record.size < 0 or not _valid_digest(record.sha256):
        raise ArtifactError(f"Artifact size or digest is invalid: {metadata_path}")
    expected_media = {
        ArtifactKind.RAW: "audio/wav",
        ArtifactKind.MASTER: "audio/wav",
        ArtifactKind.AUDITION: "audio/wav",
        ArtifactKind.PREVIEW: "audio/wav",
        ArtifactKind.DELIVERY: "audio/mpeg",
        ArtifactKind.REPORT: "application/json",
    }.get(record.kind)
    if expected_media is not None and record.media_type != expected_media:
        raise ArtifactError(
            f"Artifact media type conflicts with its managed kind: {metadata_path}"
        )


def _valid_digest(value: str) -> bool:
    return len(value) == SHA256_HEX_LENGTH and all(
        c in "0123456789abcdef" for c in value
    )
