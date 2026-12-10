"""Resumable local batch synthesis backed by per-row checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from yakbox._files import atomic_write_json, safe_child, sha256_file
from yakbox.audiobook.backend import BackendSession, render_fingerprint
from yakbox.audiobook.journal import file_lock
from yakbox.audiobook.manifest import AudiobookManifest
from yakbox.contracts import is_schema_version, runtime_metadata, schema_uri
from yakbox.direct_speech import profile_request, synthesize_text
from yakbox.errors import ArtifactError, ValidationError
from yakbox.fingerprints import media_tool_fingerprint
from yakbox.speech import (
    AudioFormat,
    ChatterboxSynthesisOptions,
    SpeechArtifact,
    SpeechSynthesisRequest,
    open_speech_backend,
)
from yakbox.speech.fingerprints import speech_request_fingerprint
from yakbox.textutils import BatchRow, validate_batch_rows


@dataclass(frozen=True, slots=True)
class _BatchItem:
    path: Path
    checkpoint: Path
    request: SpeechSynthesisRequest
    fingerprint: str
    session: BackendSession | None


async def synthesize_batch(
    rows: tuple[BatchRow, ...],
    *,
    backend: str,
    voice: str,
    output: Path,
    resume: bool,
    manifest: AudiobookManifest | None = None,
    output_format: AudioFormat = AudioFormat.WAV,
    only: str | None = None,
) -> tuple[tuple[SpeechArtifact, ...], int]:
    """Render missing or stale owned outputs and report verified reuse."""
    names = tuple(_batch_name(row, output_format) for row in rows)
    if len({unicodedata.normalize("NFC", name).casefold() for name in names}) != len(
        rows
    ):
        raise ValidationError("Batch output names must be unique")
    selected = _select_rows(rows, names, only)
    validate_batch_rows(tuple(row for row, _ in selected))
    output = output.resolve()
    state = safe_child(output, output / ".yakbox-batch")
    checkpoints = (
        safe_child(state, state / "mp3") if output_format is AudioFormat.MP3 else state
    )
    media_runtime = (
        media_tool_fingerprint() if output_format is AudioFormat.MP3 else None
    )
    items = tuple(
        _batch_item(
            row,
            output / name,
            checkpoints,
            backend=backend,
            voice=voice,
            manifest=manifest,
            media_runtime=media_runtime,
        )
        for row, name in selected
    )
    with file_lock(safe_child(state, state / "batch.lock")):
        return await _render_batch(
            items,
            backend=backend,
            resume=resume,
            rerender=only is not None,
            manifest=manifest,
        )


def _batch_name(row: BatchRow, output_format: AudioFormat) -> str:
    name = row.output or f"{row.index:06d}.{output_format.value}"
    suffix = Path(name).suffix.casefold()
    allowed_suffixes = {".wav", f".{output_format.value}"}
    if (
        name.startswith(".")
        or suffix not in allowed_suffixes
        or any(char in "/\\:" or ord(char) < ord(" ") for char in name)
    ):
        raise ValidationError(
            f"Batch record {row.index} requires a plain "
            f"{output_format.value.upper()} output filename"
        )
    if suffix != f".{output_format.value}":
        return Path(name).with_suffix(f".{output_format.value}").name
    return name


def _select_rows(
    rows: tuple[BatchRow, ...], names: tuple[str, ...], only: str | None
) -> tuple[tuple[BatchRow, str], ...]:
    paired = tuple(zip(rows, names, strict=True))
    if only is None:
        return paired
    terms = tuple(dict.fromkeys(term.strip() for term in only.split(",")))
    if not terms or "" in terms:
        raise ValidationError("--only requires comma-separated row IDs or filenames")
    aliases: dict[str, set[int]] = {}
    for index, (row, name) in enumerate(paired):
        for alias in {row.row_id, row.output, name, Path(name).stem}:
            if alias is not None:
                aliases.setdefault(alias, set()).add(index)
    selected: set[int] = set()
    for term in terms:
        matches = aliases.get(term, set())
        if len(matches) != 1:
            raise ValidationError(
                f"Batch selection {term!r} must match exactly one row"
            )
        selected.update(matches)
    return tuple(pair for index, pair in enumerate(paired) if index in selected)


def _batch_item(
    row: BatchRow,
    path: Path,
    state: Path,
    *,
    backend: str,
    voice: str,
    manifest: AudiobookManifest | None,
    media_runtime: str | None,
) -> _BatchItem:
    checkpoint = state / f"{path.stem}.json"
    if path.is_symlink() or checkpoint.is_symlink():
        raise ArtifactError("Batch output and checkpoint paths must be regular files")
    if manifest is None:
        if row.profile is not None:
            raise ValidationError("Batch profiles require --manifest")
        request = _direct_row_request(row, backend=backend, voice=voice)
        fingerprint = speech_request_fingerprint(request)
        return _make_batch_item(
            path, checkpoint, request, fingerprint, None, media_runtime=media_runtime
        )
    if row.voice_uuid is not None:
        raise ValidationError("Manifest batches use a profile instead of voice_uuid")
    profile = manifest.profile(row.profile or manifest.target("default").profile)
    request = profile_request(manifest, profile, row.text, seed=row.seed)
    return _make_batch_item(
        path,
        checkpoint,
        request,
        render_fingerprint(request, profile),
        BackendSession.for_profile(profile),
        media_runtime=media_runtime,
    )


def _make_batch_item(
    path: Path,
    checkpoint: Path,
    request: SpeechSynthesisRequest,
    fingerprint: str,
    session: BackendSession | None,
    *,
    media_runtime: str | None,
) -> _BatchItem:
    if media_runtime is not None:
        request = replace(request, output_format=AudioFormat.MP3)
        fingerprint = hashlib.sha256(
            f"batch-mp3-v1:{fingerprint}:{media_runtime}".encode()
        ).hexdigest()
    return _BatchItem(path, checkpoint, request, fingerprint, session)


def _direct_row_request(
    row: BatchRow, *, backend: str, voice: str
) -> SpeechSynthesisRequest:
    if row.seed is not None and backend.casefold() not in {
        "local",
        "chatterbox",
        "chatterbox-local",
    }:
        raise ValidationError(
            f"Batch record {row.index}: a seed requires local Chatterbox"
        )
    return SpeechSynthesisRequest(
        text=row.text,
        voice=row.voice_uuid or voice,
        backend=backend,
        chatterbox=(
            ChatterboxSynthesisOptions(seed=row.seed) if row.seed is not None else None
        ),
    )


async def _render_batch(
    items: tuple[_BatchItem, ...],
    *,
    backend: str,
    resume: bool,
    rerender: bool,
    manifest: AudiobookManifest | None,
) -> tuple[tuple[SpeechArtifact, ...], int]:
    records = tuple(
        _read_checkpoint(item, allow_existing=resume or rerender) for item in items
    )
    artifacts = []
    reused = 0
    service = None
    active = None
    async with AsyncExitStack() as stack:
        for item, record in zip(items, records, strict=True):
            cached = _cached_artifact(item, record) if resume else None
            if cached is not None:
                artifacts.append(cached)
                reused += 1
                continue
            if service is None or item.session != active:
                await stack.aclose()
                active = item.session
                session = (
                    active.open(manifest, item.checkpoint.with_suffix(".log"))
                    if active is not None and manifest is not None
                    else open_speech_backend(backend)
                )
                service = await stack.enter_async_context(session)
            _checkpoint(item, artifact=None)
            artifact, _ = await synthesize_text(
                item.request,
                nullcontext(service),
                destination=item.path,
                overwrite=record is not None,
            )
            _checkpoint(item, artifact=artifact)
            artifacts.append(artifact)
    return tuple(artifacts), reused


def _read_checkpoint(
    item: _BatchItem, *, allow_existing: bool
) -> dict[str, object] | None:
    if item.path.exists() and not allow_existing:
        raise ArtifactError(f"Output already exists: {item.path}")
    if not allow_existing or not item.checkpoint.exists():
        if item.path.exists():
            raise ArtifactError(
                f"Existing batch audio has no Yakbox checkpoint: {item.path}"
            )
        return None
    try:
        raw = json.loads(item.checkpoint.read_bytes())
    except (OSError, ValueError) as error:
        raise ArtifactError(
            f"Cannot read batch checkpoint {item.checkpoint}"
        ) from error
    if (
        not isinstance(raw, dict)
        or raw.get("$schema") != schema_uri("batch-checkpoint")
        or not is_schema_version(raw.get("schema_version"))
        or raw.get("output") != item.path.name
    ):
        raise ArtifactError(f"Invalid batch checkpoint {item.checkpoint}")
    return cast(dict[str, object], raw)


def _cached_artifact(
    item: _BatchItem, record: dict[str, object] | None
) -> SpeechArtifact | None:
    if record is None or record.get("request_fingerprint") != item.fingerprint:
        return None
    digest, size = record.get("sha256"), record.get("bytes_written")
    if (
        not isinstance(digest, str)
        or type(size) is not int
        or size <= 0
        or not item.path.is_file()
        or item.path.stat().st_size != size
        or sha256_file(item.path) != digest
    ):
        return None
    duration, rate = record.get("duration_seconds"), record.get("sample_rate")
    return SpeechArtifact(
        path=item.path,
        backend=item.request.backend,
        voice=item.request.voice,
        output_format=item.request.output_format,
        bytes_written=size,
        sha256=digest,
        duration_seconds=float(duration)
        if isinstance(duration, int | float) and math.isfinite(duration)
        else None,
        sample_rate=rate if type(rate) is int and rate > 0 else None,
    )


def _checkpoint(item: _BatchItem, *, artifact: SpeechArtifact | None) -> None:
    atomic_write_json(
        item.checkpoint,
        {
            **runtime_metadata("batch-checkpoint"),
            "output": item.path.name,
            "request_fingerprint": item.fingerprint,
            "sha256": artifact.sha256 if artifact else None,
            "bytes_written": artifact.bytes_written if artifact else None,
            "duration_seconds": artifact.duration_seconds if artifact else None,
            "sample_rate": artifact.sample_rate if artifact else None,
        },
    )
