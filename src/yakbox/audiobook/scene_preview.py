"""Render a bounded passage using its planned speaker routes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import safe_child, sha256_file
from yakbox.audio.processes import run_media
from yakbox.audiobook.artifacts import (
    ArtifactKind,
    ArtifactRecord,
    write_artifact_record,
)
from yakbox.audiobook.backend import BackendSession, chunk_request, resolved_speech
from yakbox.audiobook.journal import new_run_id
from yakbox.audiobook.manifest import AudiobookManifest, BackendProfile, BuildTarget
from yakbox.audiobook.planner import (
    BuildStage,
    PauseChunk,
    SpeechChunk,
    plan_audiobook,
    profile_from_route,
    select_chapters,
)
from yakbox.audiobook.sources import normalize_manifest
from yakbox.audiobook.synthesis import normalize_speech_wavs
from yakbox.errors import ValidationError
from yakbox.speech.chunking import chunk_text
from yakbox.speech.pacing import pace_joins
from yakbox.speech.waves import WavJoinPart, concatenate_wavs, write_silence

_MAX_SCENE_CHARACTERS = 2_000
_MAX_SCENE_PAUSE_MS = 30_000

type _SceneParts = tuple[SpeechChunk | PauseChunk, ...]


async def preview_scene(
    manifest: AudiobookManifest,
    *,
    target_name: str,
    profile_override: str | None,
    chapter_selector: str | None,
    lines: tuple[int, int] | None,
) -> ArtifactRecord:
    """Render a bounded sample with the speaker routes used by the build."""
    document = normalize_manifest(manifest, target_name=target_name)
    chapters = select_chapters(document.chapters, chapter_selector)
    if not chapters or (chapter_selector is not None and len(chapters) != 1):
        raise ValidationError("Choose exactly one chapter for the preview")
    plan = plan_audiobook(
        manifest,
        document,
        target_name=target_name,
        profile_override=profile_override,
        chapter_selector=chapters[0].id,
    )
    nodes = tuple(node for node in plan.nodes if node.stage is BuildStage.SYNTHESIZE)
    if len(nodes) != 1:
        raise ValidationError("A scene preview needs exactly one chapter")
    node = nodes[0]
    planned = tuple(node.iter_parts())
    parts = _opening_parts(planned) if lines is None else _scene_parts(planned, lines)
    primary = manifest.profile(plan.profile)
    target = manifest.target(target_name)
    output = target.output_root
    run_id = new_run_id()
    root = safe_child(output, output / "previews" / run_id)
    root.mkdir(parents=True, exist_ok=False)
    destination = root / "scene.wav"
    with TemporaryDirectory(dir=root) as staging:
        voices = await _render_scene(
            manifest,
            primary,
            parts,
            Path(staging),
            destination,
            chapter_id=node.chapter_id,
            target=target,
        )
    digest = sha256_file(destination)
    record = ArtifactRecord(
        schema_version=1,
        id=f"preview:{run_id}:scene",
        kind=ArtifactKind.PREVIEW,
        path=destination,
        sha256=digest,
        size=destination.stat().st_size,
        fingerprint=digest,
        target=target_name,
        run_id=run_id,
        protected=False,
        media_type="audio/wav",
        logical_voice=voices[0] if len(voices) == 1 else None,
        logical_voices=voices,
    )
    write_artifact_record(record, root=output)
    return record


def _opening_parts(parts: _SceneParts) -> _SceneParts:
    selected: list[SpeechChunk | PauseChunk] = []
    speech_chars = pause_ms = 0
    for part in parts:
        if isinstance(part, SpeechChunk):
            if len(part.text) > _MAX_SCENE_CHARACTERS and speech_chars == 0:
                excerpt = chunk_text(part.text, _MAX_SCENE_CHARACTERS)[0]
                selected.append(replace(part, text=excerpt))
                break
            speech_chars += len(part.text)
        else:
            pause_ms += part.milliseconds
        if speech_chars > _MAX_SCENE_CHARACTERS or pause_ms > _MAX_SCENE_PAUSE_MS:
            break
        selected.append(part)
    if not any(isinstance(part, SpeechChunk) for part in selected):
        raise ValidationError(
            "Choose source lines containing a short passage of speech"
        )
    return tuple(selected)


def _scene_parts(parts: _SceneParts, lines: tuple[int, int]) -> _SceneParts:
    first, last = lines
    selected = tuple(
        part
        for part in parts
        if part.source is not None
        and part.source.start_line <= last
        and part.source.end_line >= first
    )
    speech_chars = sum(
        len(part.text) for part in selected if isinstance(part, SpeechChunk)
    )
    pause_ms = sum(
        part.milliseconds for part in selected if isinstance(part, PauseChunk)
    )
    if not speech_chars:
        raise ValidationError("The requested lines contain no planned speech")
    if speech_chars > _MAX_SCENE_CHARACTERS or pause_ms > _MAX_SCENE_PAUSE_MS:
        raise ValidationError(
            "Choose a scene with at most 2,000 characters and 30 seconds of pauses"
        )
    return selected


async def _render_scene(
    manifest: AudiobookManifest,
    primary: BackendProfile,
    parts: _SceneParts,
    staging: Path,
    destination: Path,
    *,
    chapter_id: str,
    target: BuildTarget,
) -> tuple[str, ...]:
    paths = tuple(staging / f"{index}.wav" for index in range(len(parts)))
    voices: dict[str, None] = {}
    speech_paths: list[Path] = []
    async with BackendSession.for_profile(primary).open(
        manifest, destination.parent / "logs" / "local-worker.log"
    ) as service:
        for index, (part, path) in enumerate(zip(parts, paths, strict=True)):
            if isinstance(part, PauseChunk):
                continue
            profile = profile_from_route(manifest, part.route, primary)
            request = chunk_request(
                manifest,
                chapter_id,
                index=index,
                chunk_id=part.id,
                chunk=part.text,
                profile=profile,
            )
            await service.synthesize_to_file(request, path)
            speech_paths.append(path)
            voices[profile.voice] = None
    channels, width, rate = await run_media(
        normalize_speech_wavs,
        tuple(speech_paths),
        preferred_sample_rate=resolved_speech(primary, manifest).sample_rate or 24_000,
    )
    joins = tuple(
        _scene_join(part, path, channels=channels, width=width, rate=rate)
        for part, path in zip(parts, paths, strict=True)
    )
    joins = tuple(
        replace(part, pause_after_ms=target.pause_after(part.boundary))
        for part in joins
    )
    gaps = tuple(
        part.gap_after_ms if isinstance(part, SpeechChunk) else None for part in parts
    )
    joins = await run_media(pace_joins, joins, gaps)
    await run_media(concatenate_wavs, joins, destination)
    return tuple(voices)


def _scene_join(
    part: SpeechChunk | PauseChunk, path: Path, *, channels: int, width: int, rate: int
) -> WavJoinPart:
    if isinstance(part, SpeechChunk):
        return WavJoinPart(path, part.boundary)
    write_silence(
        path, part.milliseconds, sample_rate=rate, channels=channels, sample_width=width
    )
    return WavJoinPart(path, explicit_pause=True)
