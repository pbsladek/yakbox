"""Audiobook mastering, verification, encoding, and inspection stages."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from yakbox._files import atomic_write_json, sha256_file
from yakbox.audio import (
    AudioInspection,
    AudioQualityPolicy,
    encode_mp3,
    inspect_audio,
    master_wav,
)
from yakbox.audio.master import DEFAULT_WAV_BIT_DEPTH, convert_wav_bit_depth, copy_audio
from yakbox.audio.processes import run_media
from yakbox.audiobook.alignment import build_aligner
from yakbox.audiobook.assembly_manifest import (
    assembly_manifest_path,
    load_assembly_manifest,
    record_master_timing,
)
from yakbox.audiobook.chapter_cues import chapter_voice_mix, mix_planned_chapter
from yakbox.audiobook.manifest import (
    AudiobookManifest,
    BuildTarget,
)
from yakbox.audiobook.planner import (
    BuildPlan,
    BuildStage,
    PlanNode,
)
from yakbox.audiobook.sources import (
    Chapter,
    NormalizedDocument,
    SpeechSegment,
)
from yakbox.contracts import runtime_metadata
from yakbox.errors import (
    ArtifactError,
    BuildError,
    ValidationError,
)
from yakbox.whisper_qa import verify_manuscript


async def master_chapter(
    node: PlanNode,
    plan: BuildPlan,
    target: BuildTarget,
    media_semaphore: asyncio.Semaphore,
    *,
    manifest: AudiobookManifest,
    document: NormalizedDocument,
) -> str | None:
    chapter = _chapter(document, node.chapter_id)
    synthesis = next(
        plan_node for plan_node in plan.nodes if plan_node.id == node.dependencies[0]
    )
    voice_mix = chapter_voice_mix(
        manifest, target, tuple(route.speaker for route in synthesis.chunk_routes)
    )
    timeline_path = assembly_manifest_path(
        manifest.root, target=target.name, chapter_id=chapter.id
    )
    needs_mix = bool(chapter.audio_cues or voice_mix.active)
    async with media_semaphore:
        timeline = await _master_source_timeline(
            timeline_path, manifest.root, required=needs_mix
        )
        if not needs_mix:
            await _master_audio(synthesis.output, node.output, target)
            insertions = ()
        else:
            if timeline is None:
                raise ArtifactError("Audio mixing requires a chapter assembly timeline")
            node.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=node.output.parent) as staging:
                mix = await run_media(
                    mix_planned_chapter,
                    manifest,
                    chapter,
                    synthesis.output,
                    Path(staging),
                    timeline=timeline,
                    fingerprint=synthesis.fingerprint,
                    sources=synthesis.chunk_sources,
                    voice_mix=voice_mix,
                )
                await _master_audio(
                    mix.path, node.output, target, channels=2 if voice_mix.stereo else 1
                )
                insertions = mix.insertions
        if (
            timeline is not None
            and timeline.get("synthesis_fingerprint") == synthesis.fingerprint
        ):
            digest = await run_media(sha256_file, node.output)
            await run_media(
                record_master_timing,
                timeline_path,
                timeline,
                digest,
                insertions,
                workspace=manifest.root,
                sources=synthesis.chunk_sources,
            )
            return digest
    return None


async def _master_source_timeline(
    path: Path, workspace: Path, *, required: bool
) -> dict[str, object] | None:
    if required:
        return await run_media(load_assembly_manifest, path, workspace=workspace)
    if path.is_file():
        with suppress(ValidationError):
            return await run_media(load_assembly_manifest, path, workspace=workspace)
    return None


async def _master_audio(
    source: Path, destination: Path, target: BuildTarget, *, channels: int = 1
) -> None:
    if target.mastering:
        await run_media(
            master_wav,
            source,
            destination,
            sample_rate=target.wav_sample_rate,
            loudness_lufs=target.mastering_lufs,
            true_peak_dbfs=target.mastering_true_peak_dbfs,
            overwrite=True,
            bit_depth=target.wav_bit_depth or DEFAULT_WAV_BIT_DEPTH,
            channels=channels,
        )
    elif target.wav_bit_depth is not None:
        await run_media(
            convert_wav_bit_depth, source, destination, target.wav_bit_depth
        )
    else:
        await run_media(
            copy_audio,
            source,
            destination,
            overwrite=True,
        )


async def verify_chapter(
    node: PlanNode,
    plan: BuildPlan,
    document: NormalizedDocument,
    manifest: AudiobookManifest,
) -> None:
    source = _dependency_output(plan, node, BuildStage.MASTER)
    chapter = _chapter(document, node.chapter_id)
    expected_text = " ".join(
        segment.text
        for segment in chapter.segments
        if isinstance(segment, SpeechSegment)
    )
    aligner = build_aligner(
        manifest,
        prompted_timing=False,
        prompt_sensitivity=False,
    )
    report = await verify_manuscript(
        source,
        chapter.source_path,
        expected_text,
        language=manifest.book.language,
        model=manifest.short_utterances.alignment_model,
        revision=manifest.short_utterances.alignment_revision,
        aligner=aligner,
        cache_root=(
            manifest.whisper_qa.cache_directory
            if manifest.whisper_qa.cache_enabled
            else None
        ),
        token_aliases=_chapter_token_aliases(manifest),
    )
    atomic_write_json(node.output, report.to_dict())
    if not report.accepted:
        raise ArtifactError(
            f"Chapter manuscript verification rejected {node.chapter_id}; "
            f"review {node.output}"
        )


async def encode_chapter(
    node: PlanNode,
    plan: BuildPlan,
    document: NormalizedDocument,
    manifest: AudiobookManifest,
    *,
    target: BuildTarget,
    media_semaphore: asyncio.Semaphore,
) -> None:
    source = _dependency_output(plan, node, BuildStage.MASTER)
    chapter = _chapter(document, node.chapter_id)
    book = target.book_metadata(manifest.book)
    async with media_semaphore:
        await run_media(
            encode_mp3,
            source,
            node.output,
            bitrate=target.mp3_bitrate,
            quality=target.mp3_quality,
            title=chapter.title,
            album=book.title,
            artist=book.author or book.narrator,
            album_artist=book.author,
            composer=book.narrator,
            subtitle=book.subtitle,
            genre=manifest.book.genre,
            publisher=manifest.book.publisher,
            copyright=manifest.book.copyright,
            language=manifest.book.language,
            date=manifest.book.publication_date,
            cover=manifest.book.cover,
            track=chapter.order,
            track_total=len(document.chapters),
            overwrite=True,
        )


async def inspect_chapter(
    node: PlanNode,
    plan: BuildPlan,
    target: BuildTarget,
    media_semaphore: asyncio.Semaphore,
) -> None:
    policy = quality_policy(target)

    async def inspect(stage: BuildStage) -> AudioInspection:
        path = _dependency_output(plan, node, stage)
        async with media_semaphore:
            return await run_media(inspect_audio, path, quality=policy)

    try:
        async with asyncio.TaskGroup() as tasks:
            master = tasks.create_task(inspect(BuildStage.MASTER))
            mp3 = tasks.create_task(inspect(BuildStage.ENCODE_MP3))
    except ExceptionGroup as error:
        # Expose the media error so callers can classify the failure.
        raise error.exceptions[0] from error
    inspected = (master.result(), mp3.result())
    invalid = tuple(
        issue
        for inspection in inspected
        if not inspection.valid
        for issue in inspection.issues
    )
    if invalid:
        raise ArtifactError(
            f"Audio inspection failed for {node.chapter_id}: {'; '.join(invalid)}"
        )
    atomic_write_json(
        node.output,
        {
            **runtime_metadata("audiobook-chapter-inspection"),
            "chapter_id": node.chapter_id,
            "inspections": [
                inspection.to_dict(root=target.output_root) for inspection in inspected
            ],
        },
    )


def quality_policy(target: BuildTarget) -> AudioQualityPolicy:
    return AudioQualityPolicy(
        minimum_loudness_lufs=target.quality_min_lufs,
        maximum_loudness_lufs=target.quality_max_lufs,
        maximum_true_peak_dbfs=target.quality_max_true_peak_dbfs,
        maximum_leading_silence_seconds=target.quality_max_leading_silence_seconds,
        maximum_trailing_silence_seconds=target.quality_max_trailing_silence_seconds,
    )


def _dependency_output(plan: BuildPlan, node: PlanNode, stage: BuildStage) -> Path:
    by_id = {candidate.id: candidate for candidate in plan.nodes}
    pending = list(node.dependencies)
    visited: set[str] = set()
    while pending:
        dependency = pending.pop(0)
        if dependency in visited:
            continue
        visited.add(dependency)
        candidate = by_id.get(dependency)
        if candidate is None:
            continue
        if candidate.stage is stage:
            return candidate.output
        pending.extend(candidate.dependencies)
    raise BuildError(f"{node.id} lacks {stage.value} dependency")


def _chapter(document: NormalizedDocument, chapter_id: str) -> Chapter:
    for chapter in document.chapters:
        if chapter.id == chapter_id:
            return chapter
    raise BuildError(f"Unknown planned chapter: {chapter_id}")


def _chapter_token_aliases(
    manifest: AudiobookManifest,
) -> dict[str, tuple[str, ...]]:
    short_aliases = manifest.short_utterances.alignment_alias_map
    chapter_aliases = manifest.whisper_qa.manuscript_alias_map
    return {
        word: tuple(
            dict.fromkeys(
                (*short_aliases.get(word, ()), *chapter_aliases.get(word, ()))
            )
        )
        for word in sorted(short_aliases.keys() | chapter_aliases.keys())
    }
