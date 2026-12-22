"""File-backed synthesis cache inventory and cleanup."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from yakbox._files import atomic_write_json, safe_child, sha256_file
from yakbox.audio.crop import wav_duration_seconds
from yakbox.audio.master import copy_audio
from yakbox.audiobook.journal import synthesis_cache_lock
from yakbox.contracts import is_schema_version, is_string_dict
from yakbox.errors import ArtifactError, BuildError
from yakbox.fingerprints import backend_runtime_fingerprint
from yakbox.speech.drama3_edges import cached_edge_issue
from yakbox.speech.models import SpeechSynthesisRequest

_CACHE_PATH = Path(".yakbox/cache/synthesis")
_WORKSPACE_PARENT_INDEX = len(_CACHE_PATH.parts) - 1


class SpeechCacheUnavailableError(BuildError):
    """A cache-only build cannot access the required rendered speech."""

    code = "speech_cache_unavailable"


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """One reusable synthesis cache entry and its validation state."""

    fingerprint: str
    audio_path: Path
    metadata_path: Path
    size: int
    modified_at: datetime
    valid: bool
    pinned: bool = False
    synthesis_kind: str | None = None
    text_sha256: str | None = None
    backend: str | None = None
    profile: str | None = None

    def to_dict(self, *, root: Path) -> dict[str, object]:
        """Serialize a cache entry relative to the workspace root."""
        return {
            "fingerprint": self.fingerprint,
            "path": self.audio_path.relative_to(root).as_posix(),
            "size": self.size,
            "modified_at": self.modified_at.isoformat(),
            "valid": self.valid,
            "pinned": self.pinned,
            "synthesis_kind": self.synthesis_kind,
            "text_sha256": self.text_sha256,
            "backend": self.backend,
            "profile": self.profile,
        }


@dataclass(frozen=True, slots=True)
class CacheInventory:
    """Snapshot of all synthesis cache entries in a workspace."""

    entries: tuple[CacheEntry, ...]

    @property
    def total_bytes(self) -> int:
        """Return the total bytes represented by all cache entries."""
        return sum(entry.size for entry in self.entries)

    @property
    def invalid_entries(self) -> int:
        """Return the number of entries that failed cache validation."""
        return sum(not entry.valid for entry in self.entries)

    def to_dict(self, *, root: Path) -> dict[str, object]:
        """Serialize the complete cache inventory."""
        return {
            "schema_version": 1,
            "entry_count": len(self.entries),
            "total_bytes": self.total_bytes,
            "invalid_entries": self.invalid_entries,
            "entries": [entry.to_dict(root=root) for entry in self.entries],
        }


@dataclass(frozen=True, slots=True)
class CacheCleanupPlan:
    """Deterministic set of cache entries selected for removal."""

    cache_root: Path
    candidates: tuple[CacheEntry, ...]
    bytes_reclaimed: int

    def to_dict(self, *, workspace: Path) -> dict[str, object]:
        """Serialize a deterministic cache cleanup plan."""
        return {
            "schema_version": 1,
            "cache_root": self.cache_root.relative_to(workspace).as_posix(),
            "candidate_count": len(self.candidates),
            "bytes_reclaimed": self.bytes_reclaimed,
            "candidates": [entry.to_dict(root=workspace) for entry in self.candidates],
        }


def inventory_synthesis_cache(workspace: Path) -> CacheInventory:
    """Return valid and invalid reusable synthesis entries for a workspace."""
    root = _cache_root(workspace)
    if not root.exists():
        return CacheInventory(())
    entries: list[CacheEntry] = []
    pinned = _pinned_fingerprints(workspace)
    audio_paths = set(root.glob("*/*.wav"))
    audio_paths.update(
        path.with_suffix(".wav")
        for path in root.glob("*/*.json")
        if re.fullmatch(r"[0-9a-f]{64}", path.stem)
        and path.parent.name == path.stem[:2]
    )
    for audio in sorted(audio_paths):
        metadata = audio.with_suffix(".json")
        safe_child(root, audio)
        safe_child(root, metadata)
        if audio.parent.is_symlink():
            raise ArtifactError(f"Cache shard directory is a symlink: {audio.parent}")
        try:
            if audio.is_file():
                status = audio.stat()
            elif not audio.exists() and metadata.is_file():
                status = metadata.stat()
            else:
                continue
        except FileNotFoundError:
            continue
        fingerprint = audio.stem
        details = _entry_details(metadata)
        entries.append(
            CacheEntry(
                fingerprint=fingerprint,
                audio_path=audio,
                metadata_path=metadata,
                size=status.st_size,
                modified_at=datetime.fromtimestamp(status.st_mtime, tz=UTC),
                valid=cache_miss_reason(audio, metadata, fingerprint, details) is None,
                pinned=fingerprint in pinned,
                synthesis_kind=_string_or_none(details.get("synthesis_kind")),
                text_sha256=_request_string(details, "text_sha256"),
                backend=_request_string(details, "backend"),
                profile=_request_string(details, "profile"),
            )
        )
    return CacheInventory(tuple(entries))


def plan_cache_cleanup(
    workspace: Path,
    *,
    max_age_days: int | None = None,
    max_bytes: int | None = None,
) -> CacheCleanupPlan:
    """Plan deterministic cache cleanup without deleting files."""
    if max_age_days is not None and max_age_days < 0:
        raise ArtifactError("Cache max age must be non-negative")
    if max_bytes is not None and max_bytes < 0:
        raise ArtifactError("Cache byte limit must be non-negative")
    inventory = inventory_synthesis_cache(workspace)
    candidates = {
        entry for entry in inventory.entries if not entry.valid and not entry.pinned
    }
    if max_age_days is not None:
        cutoff = datetime.now(UTC) - timedelta(days=max_age_days)
        candidates.update(
            entry
            for entry in inventory.entries
            if entry.modified_at < cutoff and not entry.pinned
        )
    if max_bytes is not None:
        retained = sorted(
            (
                entry
                for entry in inventory.entries
                if entry not in candidates and not entry.pinned
            ),
            key=lambda entry: entry.modified_at,
            reverse=True,
        )
        retained_bytes = sum(entry.size for entry in retained)
        for entry in reversed(retained):
            if retained_bytes <= max_bytes:
                break
            candidates.add(entry)
            retained_bytes -= entry.size
    selected = tuple(sorted(candidates, key=lambda entry: str(entry.audio_path)))
    return CacheCleanupPlan(
        cache_root=_cache_root(workspace),
        candidates=selected,
        bytes_reclaimed=sum(entry.size for entry in selected),
    )


def apply_cache_cleanup(plan: CacheCleanupPlan) -> int:
    """Apply a previously computed cache plan and return removed entry count."""
    if len(plan.cache_root.parents) <= _WORKSPACE_PARENT_INDEX:
        raise ArtifactError("Invalid synthesis cache cleanup root")
    workspace = plan.cache_root.parents[_WORKSPACE_PARENT_INDEX]
    if plan.cache_root != _cache_root(workspace):
        raise ArtifactError("Invalid synthesis cache cleanup root")
    if not plan.candidates and not plan.cache_root.exists():
        return 0
    with synthesis_cache_lock(workspace, shared=False):
        _validate_cleanup_plan(plan, workspace)
        for entry in plan.candidates:
            for path in (entry.audio_path, entry.metadata_path):
                safe_child(plan.cache_root, path)
                path.unlink(missing_ok=True)
        for directory in sorted(plan.cache_root.glob("*"), reverse=True):
            if directory.is_dir():
                with suppress(OSError):
                    directory.rmdir()
        return len(plan.candidates)


def _cache_root(workspace: Path) -> Path:
    workspace = workspace.resolve()
    root = workspace / _CACHE_PATH
    safe_child(workspace, root)
    return root


def _validate_cleanup_plan(plan: CacheCleanupPlan, workspace: Path) -> None:
    current = {
        entry.audio_path: entry
        for entry in inventory_synthesis_cache(workspace).entries
    }
    for entry in plan.candidates:
        if entry.pinned or current.get(entry.audio_path) != entry:
            raise ArtifactError(
                f"Cache cleanup candidate changed after planning: {entry.audio_path}"
            )


def chunk_cache_paths(workspace: Path, fingerprint: str) -> tuple[Path, Path]:
    root = _cache_root(workspace)
    audio = safe_child(root, root / fingerprint[:2] / f"{fingerprint}.wav")
    return audio, safe_child(root, audio.with_suffix(".json"))


def cache_miss_reason(
    audio: Path,
    metadata: Path,
    fingerprint: str,
    details: dict[str, object] | None = None,
) -> str | None:
    try:
        if not audio.exists() and not metadata.exists():
            return "cache_entry_missing"
        if not audio.is_file() or not metadata.is_file():
            return "cache_entry_incomplete"
        if details is None:
            details = _entry_details(metadata)
        if (
            not is_schema_version(details.get("schema_version"))
            or details.get("fingerprint") != fingerprint
            or details.get("size") != audio.stat().st_size
            or details.get("sha256") != sha256_file(audio)
        ):
            return "cache_metadata_mismatch"
        wav_duration_seconds(audio)
        issue = (
            cached_edge_issue(audio, str(details["sha256"]))
            if _request_string(details, "backend") == "drama3"
            else None
        )
    except ArtifactError:
        return "cache_wav_invalid"
    except OSError:
        return "cache_entry_unreadable"
    return f"cache_{issue}" if issue else None


def cached_chunk(workspace: Path, fingerprint: str) -> Path | None:
    audio, metadata = chunk_cache_paths(workspace, fingerprint)
    if cache_miss_reason(audio, metadata, fingerprint) is None:
        return audio
    return None


def _entry_details(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return {}
    return value if is_string_dict(value) else {}


def _request_string(value: dict[str, object], key: str) -> str | None:
    request = value.get("request")
    if not isinstance(request, dict):
        return None
    return _string_or_none(request.get(key))


def _string_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _pinned_fingerprints(workspace: Path) -> frozenset[str]:
    root = workspace.resolve() / ".yakbox" / "assemblies"
    values: set[str] = set()
    if not root.exists():
        return frozenset()
    for path in root.glob("**/*.json"):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError, UnicodeDecodeError, json.JSONDecodeError:
            continue
        if not _assembly_audio_is_current(raw, workspace):
            continue
        chunks = raw.get("chunks") if isinstance(raw, dict) else None
        if not isinstance(chunks, list):
            continue
        values.update(
            fingerprint
            for chunk in chunks
            if isinstance(chunk, dict)
            and isinstance((fingerprint := chunk.get("cache_fingerprint")), str)
        )
    return frozenset(values)


def _assembly_audio_is_current(value: object, workspace: Path) -> bool:
    if not isinstance(value, dict):
        return False
    raw_path = value.get("raw_audio")
    digest = value.get("raw_sha256")
    if not isinstance(raw_path, str) or not isinstance(digest, str):
        return False
    root = workspace.resolve()
    path = Path(raw_path)
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    return (
        resolved.is_relative_to(root)
        and resolved.is_file()
        and sha256_file(resolved) == digest
    )


def store_cached_chunk(
    workspace: Path,
    fingerprint: str,
    source: Path,
    *,
    request: SpeechSynthesisRequest | None = None,
    synthesis_kind: str = "unknown",
) -> None:
    audio, metadata = chunk_cache_paths(workspace, fingerprint)
    audio.parent.mkdir(parents=True, exist_ok=True)
    # A hard link is safe because normalization replaces the staging file.
    if source.is_symlink():
        copy_audio(source, audio, overwrite=True)
    else:
        materialize_cached_chunk(source, audio)
    value: dict[str, object] = {
        "schema_version": 1,
        "kind": "synthesis_chunk",
        "synthesis_kind": synthesis_kind,
        "fingerprint": fingerprint,
        "sha256": sha256_file(audio),
        "size": audio.stat().st_size,
    }
    if request is not None:
        value["request"] = _cache_request_metadata(request)
    atomic_write_json(metadata, value)


def _cache_request_metadata(request: SpeechSynthesisRequest) -> dict[str, object]:
    chatterbox = request.chatterbox
    return {
        "text_sha256": hashlib.sha256(request.text.encode()).hexdigest(),
        "characters": len(request.text),
        "backend": request.backend,
        "backend_runtime": backend_runtime_fingerprint(request.backend),
        "profile": request.profile,
        "voice": request.voice,
        "sample_rate": request.sample_rate,
        "reference_audio_sha256": (
            sha256_file(request.reference_audio) if request.reference_audio else None
        ),
        "chatterbox": chatterbox.to_dict() if chatterbox is not None else None,
    }


def materialize_cached_chunk(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        copy_audio(source, destination, overwrite=True)
