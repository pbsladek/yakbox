"""Chapter synthesis, chunk rendering, and incremental join verification."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import wave
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from yakbox._files import atomic_write_json, sha256_file
from yakbox.audio import master_wav
from yakbox.audio.crop import wav_duration_seconds
from yakbox.audio.processes import run_media
from yakbox.audiobook.alignment import build_aligner
from yakbox.audiobook.assembly_manifest import (
    assembly_manifest_path,
    create_assembly_manifest,
    write_assembly_manifest,
)
from yakbox.audiobook.backend import (
    BuildSpeechSession,
    chunk_request,
    phoneme_policy_fingerprint,
    render_fingerprint,
    resolved_speech,
)
from yakbox.audiobook.cache import cached_chunk as _cached_chunk
from yakbox.audiobook.cache import (
    materialize_cached_chunk,
    store_cached_chunk,
)
from yakbox.audiobook.manifest import (
    AudiobookManifest,
    BackendProfile,
    BuildTarget,
    ChatterboxOptions,
)
from yakbox.audiobook.planner import (
    ChunkRoute,
    PauseChunk,
    PlanNode,
    ShortUtteranceMarker,
    SpeechChunk,
    profile_from_route,
)
from yakbox.audiobook.planner import effective_chunk_ids as _node_chunk_ids
from yakbox.audiobook.repairs import find_approved_repair
from yakbox.audiobook.sources import (
    AttributionContext,
    AttributionContextPosition,
    SourceLocation,
)
from yakbox.contracts import runtime_metadata
from yakbox.errors import (
    ArtifactError,
    BuildError,
    stable_error_code,
)
from yakbox.local_phoneme_alignment import open_phoneme_aligner
from yakbox.speech import (
    BatchTextToSpeechService,
    SpeechSynthesisRequest,
    TextToSpeechService,
)
from yakbox.speech.alignment import SpeechAligner, WindowSpeechAligner
from yakbox.speech.memory import is_memory_failure
from yakbox.speech.pacing import pace_joins
from yakbox.speech.phonemes import PhonemeAligner
from yakbox.speech.short_synthesis import synthesize_short_utterance
from yakbox.speech.short_utterances import (
    CarrierRecipe,
    ShortUtteranceFailure,
    ShortUtteranceStrategy,
    carrier_recipes,
)
from yakbox.speech.waves import (
    WavJoinBoundary,
    WavJoinPart,
    concatenate_wavs,
    wav_join_boundaries,
    wav_part_timings,
    write_silence,
)
from yakbox.whisper_cache import CachedWhisperAligner
from yakbox.whisper_qa import JoinSpecification, inspect_joins, verify_manuscript


@dataclass(frozen=True, slots=True)
class _PendingShortUtterance:
    request: SpeechSynthesisRequest
    destination: Path
    fingerprint: str
    chunk_index: int
    recipes: tuple[CarrierRecipe, ...]
    qa_directory: Path | None


@dataclass(frozen=True, slots=True)
class _PreparedSynthesisChunks:
    pending: tuple[tuple[SpeechSynthesisRequest, Path, str], ...]
    short_pending: tuple[_PendingShortUtterance, ...]
    cache_fingerprints: tuple[str | None, ...]


async def synthesize_chapter(
    node: PlanNode,
    profile: BackendProfile,
    target: BuildTarget,
    manifest: AudiobookManifest,
    speech: BuildSpeechSession,
    *,
    media_semaphore: asyncio.Semaphore,
    release_speech: Callable[[], Awaitable[None]] | None,
) -> None:
    primary_sample_rate = resolved_speech(profile, manifest).sample_rate
    chunk_paths = [
        node.output.with_name(f".{node.output.stem}.chunk-{index:04d}.wav")
        for index in range(1, len(node.chunks) + 1)
    ]
    try:
        for path in chunk_paths:
            path.unlink(missing_ok=True)
        aligner: WindowSpeechAligner | None = (
            build_aligner(manifest)
            if _uses_alignment_for_synthesis(node, manifest)
            else None
        )
        if aligner is not None and manifest.whisper_qa.cache_enabled:
            aligner = CachedWhisperAligner(
                aligner,
                manifest.whisper_qa.cache_directory,
            )
        phoneme_aligner: PhonemeAligner | None = (
            open_phoneme_aligner(
                manifest.whisper_qa.phoneme_backend,
                model=manifest.whisper_qa.phoneme_model,
                revision=manifest.whisper_qa.phoneme_revision,
                timeout_seconds=manifest.whisper_qa.phoneme_timeout_seconds,
            )
            if aligner is not None and manifest.whisper_qa.phoneme_alignment
            else None
        )
        prepared = _prepare_synthesis_chunks(
            node,
            chunk_paths,
            default_profile=profile,
            target=target,
            manifest=manifest,
            workspace=manifest.root,
            aligner_fingerprint=(
                ":".join(
                    (
                        aligner.fingerprint,
                        phoneme_aligner.fingerprint,
                    )
                )
                if aligner is not None and phoneme_aligner is not None
                else (aligner.fingerprint if aligner else None)
            ),
        )
        try:
            await _render_prepared(
                prepared,
                speech,
                manifest,
                aligner=aligner,
                phoneme_aligner=phoneme_aligner,
                report_path=target.output_root
                / "qa"
                / "short-utterances"
                / node.chapter_id
                / "preflight.json",
            )
        except Exception as error:
            raise _chunk_failure(node, chunk_paths, manifest.root, error) from error
        if release_speech is not None:
            await release_speech()
        async with media_semaphore:
            wav_params = await run_media(
                _normalize_synthesis_chunks,
                node,
                chunk_paths,
                preferred_sample_rate=_synthesis_sample_rate(
                    profile, primary_sample_rate
                ),
            )
        _materialize_pause_chunks(node, chunk_paths, wav_params)
        join_parts = tuple(
            WavJoinPart(
                path,
                boundary,
                explicit_pause=node.pause_milliseconds(index) is not None,
                pause_after_ms=target.pause_after(boundary),
            )
            for index, (path, boundary) in enumerate(
                zip(chunk_paths, _node_boundaries(node), strict=True)
            )
        )
        async with media_semaphore:
            gaps = tuple(
                part.gap_after_ms if isinstance(part, SpeechChunk) else None
                for part in node.iter_parts()
            )
            if any(gap is not None for gap in gaps):
                join_parts = await run_media(pace_joins, join_parts, gaps)
            await run_media(
                concatenate_wavs,
                join_parts,
                node.output,
                overwrite=True,
                lead_ms=target.chapter_lead_ms,
                tail_ms=target.chapter_tail_ms,
            )
        if (
            aligner is not None
            and manifest.whisper_qa.chapter_verification
            and (
                changed_chunks := _incremental_changed_chunks(
                    manifest,
                    target=target,
                    node=node,
                    cache_fingerprints=prepared.cache_fingerprints,
                )
            )
            and len(changed_chunks) < len(node.chunks)
        ):
            await _verify_changed_synthesis_chunks(
                node,
                join_parts=join_parts,
                changed_indices=changed_chunks,
                aligner=aligner,
                manifest=manifest,
                target=target,
            )
        if aligner is not None and manifest.short_utterances.automatic_join_inspection:
            await _inspect_synthesis_joins(
                node,
                join_parts=join_parts,
                aligner=aligner,
                manifest=manifest,
                target=target,
                join_indices=_incremental_affected_joins(
                    manifest,
                    join_parts=join_parts,
                    target=target,
                    node=node,
                    cache_fingerprints=prepared.cache_fingerprints,
                ),
            )
        write_assembly_manifest(
            create_assembly_manifest(
                workspace=manifest.root,
                target=target.name,
                chapter_id=node.chapter_id,
                synthesis_fingerprint=node.fingerprint,
                raw_audio=node.output,
                chunk_ids=_node_chunk_ids(node),
                texts=node.chunks,
                speakers=tuple(route.speaker for route in _node_routes(node, profile)),
                profiles=tuple(route.profile for route in _node_routes(node, profile)),
                source_paths=tuple(source.path for source in node.chunk_sources),
                source_lines=tuple(
                    (source.start_line, source.end_line)
                    for source in node.chunk_sources
                ),
                boundaries=_node_boundaries(node),
                cache_fingerprints=prepared.cache_fingerprints,
                parts=join_parts,
                lead_ms=target.chapter_lead_ms,
            ),
            workspace=manifest.root,
        )
    finally:
        for path in chunk_paths:
            path.unlink(missing_ok=True)


async def _render_prepared(
    prepared: _PreparedSynthesisChunks,
    speech: BuildSpeechSession,
    manifest: AudiobookManifest,
    *,
    aligner: WindowSpeechAligner | None,
    phoneme_aligner: PhonemeAligner | None,
    report_path: Path,
) -> None:
    if prepared.short_pending:
        if aligner is None:
            raise BuildError("Short-utterance alignment was not initialized")
        await _render_short_utterances(
            list(prepared.short_pending),
            speech=speech,
            aligner=aligner,
            phoneme_aligner=phoneme_aligner,
            manifest=manifest,
            report_path=report_path,
        )
    if prepared.pending:
        if speech.batch_budget is not None:
            await _render_adaptive_chunks(
                prepared.pending, speech, workspace=manifest.root
            )
        else:
            await _render_pending_chunks(
                list(prepared.pending), await speech.get(), workspace=manifest.root
            )


def _prepare_synthesis_chunks(
    node: PlanNode,
    chunk_paths: list[Path],
    *,
    default_profile: BackendProfile,
    target: BuildTarget,
    manifest: AudiobookManifest,
    workspace: Path,
    aligner_fingerprint: str | None,
) -> _PreparedSynthesisChunks:
    pending: list[tuple[SpeechSynthesisRequest, Path, str]] = []
    short_pending: list[_PendingShortUtterance] = []
    cache_fingerprints: list[str | None] = []
    for index, (part, chunk_path) in enumerate(
        zip(node.iter_parts(), chunk_paths, strict=True), start=1
    ):
        if isinstance(part, PauseChunk):
            cache_fingerprints.append(None)
            continue
        chunk_id, chunk, route = part.id, part.text, part.route
        marker, repair_fingerprint = part.short, part.repair
        profile = profile_from_route(manifest, route, default_profile)
        if repair_fingerprint is not None:
            repair = find_approved_repair(
                manifest.root,
                target.name,
                chunk_id=chunk_id,
                text_sha256=hashlib.sha256(chunk.encode()).hexdigest(),
                profile=profile.name,
            )
            if repair is None or repair.fingerprint != repair_fingerprint:
                raise BuildError(
                    f"Approved repair became stale for {node.chapter_id} "
                    f"chunk {chunk_id}"
                )
            materialize_cached_chunk(repair.audio_path, chunk_path)
            cache_fingerprints.append(repair.fingerprint)
            continue
        request = chunk_request(
            manifest,
            node.chapter_id,
            index=index - 1,
            chunk_id=chunk_id,
            chunk=chunk,
            profile=profile,
        )
        fingerprint = _checked_render_fingerprint(request, profile, part)
        if (
            marker is not None
            and manifest.short_utterances.strategy
            is ShortUtteranceStrategy.CONTEXT_EXTRACT
        ):
            if aligner_fingerprint is None:
                raise BuildError("Short-utterance aligner fingerprint is missing")
            recipes, fingerprint = _planned_short_chunk(
                manifest,
                node,
                index=index - 1,
                request=request,
                route=route,
                default_profile=default_profile,
                aligner_fingerprint=aligner_fingerprint,
            )
            cache_fingerprints.append(fingerprint)
            cached = _cached_chunk(workspace, fingerprint)
            if cached is not None:
                materialize_cached_chunk(cached, chunk_path)
            else:
                short_pending.append(
                    _PendingShortUtterance(
                        request=request,
                        destination=chunk_path,
                        fingerprint=fingerprint,
                        chunk_index=index,
                        recipes=recipes,
                        qa_directory=_short_utterance_qa_directory(
                            target,
                            node,
                            index=index,
                            fingerprint=fingerprint,
                            word_count=marker.word_count,
                            manifest=manifest,
                        ),
                    )
                )
            continue
        cache_fingerprints.append(fingerprint)
        cached = _cached_chunk(workspace, fingerprint)
        if cached is not None:
            materialize_cached_chunk(cached, chunk_path)
        else:
            pending.append((request, chunk_path, fingerprint))
    return _PreparedSynthesisChunks(
        pending=tuple(pending),
        short_pending=tuple(short_pending),
        cache_fingerprints=tuple(cache_fingerprints),
    )


def _checked_render_fingerprint(
    request: SpeechSynthesisRequest, profile: BackendProfile, part: SpeechChunk
) -> str:
    actual = render_fingerprint(request, profile)
    if part.request_fingerprint is not None and actual != part.request_fingerprint:
        raise ChunkSynthesisError(
            f"Speech inputs changed after planning chunk {part.id}"
        )
    return actual


def _node_routes(
    node: PlanNode,
    default_profile: BackendProfile,
) -> tuple[ChunkRoute, ...]:
    if node.chunk_routes:
        return node.chunk_routes
    return tuple(ChunkRoute("narrator", default_profile.name) for _ in node.chunks)


class ChunkSynthesisError(BuildError):
    """Chunk location and error category safe for progress and durable logs."""


def _chunk_failure(
    node: PlanNode,
    chunk_paths: list[Path],
    workspace: Path,
    error: Exception,
) -> BuildError:
    failed_index = next(
        (
            index
            for index, (chunk, path) in enumerate(
                zip(node.chunks, chunk_paths, strict=True)
            )
            if node.pause_milliseconds(index) is None and not _is_readable_wav(path)
        ),
        0,
    )
    source = node.chunk_sources[failed_index]
    source_path = (
        source.path.relative_to(workspace).as_posix()
        if source.path.is_relative_to(workspace)
        else str(source.path)
    )
    return ChunkSynthesisError(
        f"{node.chapter_id} chunk {failed_index + 1} "
        f"({source_path}:{source.start_line}-{source.end_line}): "
        f"{stable_error_code(error)}"
    )


def planned_chunk_fingerprint(
    manifest: AudiobookManifest,
    node: PlanNode,
    *,
    index: int,
    request: SpeechSynthesisRequest,
    route: ChunkRoute,
    default_profile: BackendProfile,
) -> str:
    marker = _node_short_utterances(node)[index]
    if (
        marker is None
        or manifest.short_utterances.strategy
        is not ShortUtteranceStrategy.CONTEXT_EXTRACT
    ):
        return render_fingerprint(
            request, profile_from_route(manifest, route, default_profile)
        )
    aligner = build_aligner(manifest)
    phoneme = (
        open_phoneme_aligner(
            manifest.whisper_qa.phoneme_backend,
            model=manifest.whisper_qa.phoneme_model,
            revision=manifest.whisper_qa.phoneme_revision,
            timeout_seconds=manifest.whisper_qa.phoneme_timeout_seconds,
        )
        if manifest.whisper_qa.phoneme_alignment
        else None
    )
    aligner_fingerprint = (
        f"{aligner.fingerprint}:{phoneme.fingerprint}"
        if phoneme is not None
        else aligner.fingerprint
    )
    return _planned_short_chunk(
        manifest,
        node,
        index=index,
        request=request,
        route=route,
        default_profile=default_profile,
        aligner_fingerprint=aligner_fingerprint,
    )[1]


def _planned_short_chunk(
    manifest: AudiobookManifest,
    node: PlanNode,
    *,
    index: int,
    request: SpeechSynthesisRequest,
    route: ChunkRoute,
    default_profile: BackendProfile,
    aligner_fingerprint: str,
) -> tuple[tuple[CarrierRecipe, ...], str]:
    policy = manifest.short_utterances
    previous, following = _short_utterance_context(
        node,
        index,
        route,
        _node_attribution_contexts(node)[index],
    )
    recipes = carrier_recipes(
        request.text,
        policy,
        seed_material=_short_utterance_seed_material(
            manifest,
            route,
            default_profile,
            request,
            chunk_id=_node_chunk_ids(node)[index],
            chapter_id=node.chapter_id,
            chunk_index=index + 1,
        ),
        previous_context=previous,
        next_context=following,
    )
    return recipes, _short_utterance_fingerprint(
        render_fingerprint(
            request, profile_from_route(manifest, route, default_profile)
        ),
        selection=policy.selection_fingerprint,
        language=manifest.book.language,
        recipes=recipes,
        generation_fingerprint=policy.generation_fingerprint,
        extraction_fingerprint=policy.extraction_fingerprint,
        evaluation_fingerprint=policy.evaluation_fingerprint,
        aligner_fingerprint=aligner_fingerprint,
        phoneme_policy_fingerprint=phoneme_policy_fingerprint(manifest),
    )


def _short_utterance_seed_material(
    manifest: AudiobookManifest,
    route: ChunkRoute,
    default_profile: BackendProfile,
    request: SpeechSynthesisRequest,
    *,
    chunk_id: str | None = None,
    chapter_id: str,
    chunk_index: int,
) -> str:
    """Keep stable defaults while making explicit retry profiles generate anew."""
    base = chunk_id or f"{chapter_id}:{chunk_index}"
    if route.profile is None:
        return base
    default_name = (
        manifest.character(route.speaker).profile
        if manifest.characters and route.speaker is not None
        else default_profile.name
    )
    if route.profile == default_name:
        return base
    seed = request.chatterbox.seed if request.chatterbox is not None else route.seed
    return f"{base}:profile={route.profile}:seed={seed if seed is not None else 0}"


async def _render_adaptive_chunks(
    pending: tuple[tuple[SpeechSynthesisRequest, Path, str], ...],
    speech: BuildSpeechSession,
    *,
    workspace: Path,
) -> None:
    budget = speech.batch_budget
    if budget is None:
        raise BuildError("Adaptive synthesis has no memory budget")
    remaining = deque(pending)
    singleton_retried = False
    while remaining:
        size = await budget.request_size()
        batch = [remaining.popleft() for _ in range(min(size, len(remaining)))]
        try:
            await _render_pending_chunks(batch, await speech.get(), workspace=workspace)
        except (BuildError, MemoryError, OSError, RuntimeError) as error:
            if not is_memory_failure(error) or (len(batch) == 1 and singleton_retried):
                raise
            budget.reduce_after_failure(len(batch))
            await speech.release()
            # Earlier items may have usable WAVs even if the batch ran out of memory.
            failed = [item for item in batch if not _is_readable_wav(item[1])]
            remaining.extendleft(reversed(failed))
            singleton_retried = len(batch) == 1 and bool(failed)
        else:
            singleton_retried = False


async def _render_pending_chunks(
    pending: list[tuple[SpeechSynthesisRequest, Path, str]],
    service: TextToSpeechService,
    *,
    workspace: Path,
) -> None:
    try:
        if pending and isinstance(service, BatchTextToSpeechService):
            await service.synthesize_many_to_files(
                tuple((request, destination) for request, destination, _ in pending),
                overwrite=True,
            )
        else:
            for request, destination, _ in pending:
                await service.synthesize_to_file(
                    request,
                    destination,
                    overwrite=True,
                )
    finally:
        for request, destination, fingerprint in pending:
            if _is_readable_wav(destination):
                store_cached_chunk(
                    workspace,
                    fingerprint,
                    destination,
                    request=request,
                    synthesis_kind="direct",
                )


async def _render_short_utterances(
    pending: list[_PendingShortUtterance],
    *,
    speech: BuildSpeechSession,
    aligner: SpeechAligner,
    phoneme_aligner: PhonemeAligner | None,
    manifest: AudiobookManifest,
    report_path: Path,
) -> None:
    results: list[dict[str, object]] = []
    for item in pending:
        error: str | None = None
        try:
            await _synthesize_short_with_budget(
                item,
                speech,
                aligner=aligner,
                phoneme_aligner=phoneme_aligner,
                manifest=manifest,
            )
            if _is_readable_wav(item.destination):
                store_cached_chunk(
                    manifest.root,
                    item.fingerprint,
                    item.destination,
                    request=item.request,
                    synthesis_kind="context_extract",
                )
        except BuildError as caught:
            error = stable_error_code(caught)
        results.append(
            {
                "chunk_index": item.chunk_index,
                "selection_fingerprint": item.fingerprint,
                "accepted": error is None,
                "error": error,
                "qa_report": (
                    str(item.qa_directory / "report.json")
                    if item.qa_directory is not None
                    else None
                ),
            }
        )
    atomic_write_json(
        report_path,
        {
            **runtime_metadata("short-utterance-preflight"),
            "accepted": all(item["accepted"] for item in results),
            "checked_chunks": len(results),
            "failed_chunks": sum(not bool(item["accepted"]) for item in results),
            "results": results,
        },
    )
    failures = tuple(item for item in results if not item["accepted"])
    if failures:
        raise BuildError(
            f"Short-utterance preflight rejected {len(failures)} chunk(s); "
            f"review {report_path}"
        )


def _uses_context_extraction(node: PlanNode, manifest: AudiobookManifest) -> bool:
    return (
        manifest.short_utterances.strategy is ShortUtteranceStrategy.CONTEXT_EXTRACT
        and any(marker is not None for marker in _node_short_utterances(node))
    )


async def _synthesize_short_with_budget(
    item: _PendingShortUtterance,
    speech: BuildSpeechSession,
    *,
    aligner: SpeechAligner,
    phoneme_aligner: PhonemeAligner | None,
    manifest: AudiobookManifest,
) -> None:
    async def render() -> None:
        await synthesize_short_utterance(
            service=await speech.get(),
            aligner=aligner,
            request=item.request,
            destination=item.destination,
            recipes=item.recipes,
            policy=manifest.short_utterances,
            language=manifest.book.language,
            qa_directory=item.qa_directory,
            phoneme_aligner=phoneme_aligner,
            phoneme_language=manifest.whisper_qa.phoneme_language,
            minimum_phoneme_confidence=(manifest.whisper_qa.minimum_phoneme_confidence),
            candidate_cache_directory=(
                manifest.root / ".yakbox" / "cache" / "short-utterance-candidates"
            ),
        )

    try:
        await render()
    except (BuildError, MemoryError, OSError, RuntimeError) as error:
        if speech.batch_budget is None or not is_memory_failure(error):
            raise
        speech.batch_budget.reduce_after_failure(1)
        await speech.release()
        await render()


def _uses_alignment_for_synthesis(node: PlanNode, manifest: AudiobookManifest) -> bool:
    return (
        _uses_context_extraction(node, manifest)
        or manifest.whisper_qa.chapter_verification
        or (
            manifest.short_utterances.automatic_join_inspection
            and any(value is not None for value in _node_repair_fingerprints(node))
        )
    )


async def _verify_changed_synthesis_chunks(
    node: PlanNode,
    *,
    join_parts: tuple[WavJoinPart, ...],
    changed_indices: frozenset[int],
    aligner: WindowSpeechAligner,
    manifest: AudiobookManifest,
    target: BuildTarget,
) -> None:
    """Verify only changed chunk bytes before mastering and chapter-wide QA."""
    results: list[dict[str, object]] = []
    for index in sorted(changed_indices):
        if node.pause_milliseconds(index) is not None:
            continue
        verification = await verify_manuscript(
            join_parts[index].path,
            node.chunk_sources[index].path,
            node.chunks[index],
            language=manifest.book.language,
            model=manifest.short_utterances.alignment_model,
            revision=manifest.short_utterances.alignment_revision,
            aligner=aligner,
            cache_root=(
                manifest.whisper_qa.cache_directory
                if manifest.whisper_qa.cache_enabled
                else None
            ),
            token_aliases=manifest.short_utterances.alignment_alias_map,
        )
        results.append(
            {
                "chunk_id": _node_chunk_ids(node)[index],
                "chunk_index": index + 1,
                "audio_sha256": sha256_file(join_parts[index].path),
                "text_sha256": hashlib.sha256(node.chunks[index].encode()).hexdigest(),
                "accepted": verification.accepted,
                "reason_codes": list(verification.reason_codes),
                "diagnostic_reason_codes": list(verification.diagnostic_reason_codes),
                "token_accuracy": verification.token_accuracy,
                "alignment_cache": {
                    "hits": verification.alignment_cache_hits,
                    "misses": verification.alignment_cache_misses,
                },
            }
        )
    destination = (
        target.output_root / "qa" / "changed-regions" / f"{node.chapter_id}.chunks.json"
    )
    atomic_write_json(
        destination,
        {
            **runtime_metadata("whisper-changed-region-verification"),
            "chapter_id": node.chapter_id,
            "accepted": all(item["accepted"] for item in results),
            "changed_chunk_count": len(results),
            "results": results,
        },
    )
    failures = sum(not bool(item["accepted"]) for item in results)
    if failures:
        raise BuildError(
            f"Changed-region verification rejected {failures} chunk(s) in "
            f"{node.chapter_id}; review {destination}"
        )


async def _inspect_synthesis_joins(
    node: PlanNode,
    *,
    join_parts: tuple[WavJoinPart, ...],
    aligner: WindowSpeechAligner,
    manifest: AudiobookManifest,
    target: BuildTarget,
    join_indices: frozenset[int] | None = None,
) -> None:
    boundaries = tuple(
        boundary
        for boundary in wav_join_boundaries(join_parts, lead_ms=target.chapter_lead_ms)
        if join_indices is None or boundary.part_index - 1 in join_indices
    )
    if not boundaries:
        return
    report = await inspect_joins(
        node.output,
        tuple(
            specification
            for boundary in boundaries
            for specification in _boundary_join_specifications(boundary)
        ),
        language=manifest.book.language,
        model=manifest.short_utterances.alignment_model,
        revision=manifest.short_utterances.alignment_revision,
        window_seconds=manifest.short_utterances.join_inspection_window_seconds,
        coalesce_gap_seconds=manifest.whisper_qa.join_coalesce_gap_ms / 1_000,
        aligner=aligner,
    )
    destination = target.output_root / "qa" / "joins" / f"{node.chapter_id}.joins.json"
    value = report.to_dict()
    value["scope"] = _join_inspection_scope(node, join_indices)
    atomic_write_json(destination, value)
    if not report.accepted:
        failed = sum(not item.accepted for item in report.joins)
        raise BuildError(
            f"Automatic join inspection rejected {failed} join(s) in "
            f"{node.chapter_id}; review {destination}"
        )


def _join_inspection_scope(
    node: PlanNode,
    join_indices: frozenset[int] | None,
) -> dict[str, object]:
    selected = (
        tuple(range(max(0, len(node.chunks) - 1)))
        if join_indices is None
        else tuple(sorted(join_indices))
    )
    chunk_ids = _node_chunk_ids(node)
    return {
        "incremental": join_indices is not None,
        "join_indices": list(selected),
        "sources": [
            {
                "join_index": index,
                "before_chunk_id": chunk_ids[index],
                "after_chunk_id": chunk_ids[index + 1],
                "before": _source_location_dict(node.chunk_sources[index]),
                "after": _source_location_dict(node.chunk_sources[index + 1]),
            }
            for index in selected
        ],
    }


def _source_location_dict(location: SourceLocation) -> dict[str, object]:
    return {
        "path": str(location.path),
        "start_line": location.start_line,
        "end_line": location.end_line,
    }


def _boundary_join_specifications(
    boundary: WavJoinBoundary,
) -> tuple[JoinSpecification, ...]:
    kind = (
        "explicit_pause" if boundary.adjacent_to_explicit_pause else boundary.boundary
    )
    previous = JoinSpecification(
        at_seconds=boundary.previous_end_seconds,
        boundary=f"{kind}:previous_end",
    )
    if boundary.at_seconds == boundary.previous_end_seconds:
        return (previous,)
    return (
        previous,
        JoinSpecification(
            at_seconds=boundary.at_seconds,
            boundary=f"{kind}:next_start",
        ),
    )


def _node_short_utterances(
    node: PlanNode,
) -> tuple[ShortUtteranceMarker | None, ...]:
    if node.chunk_short_utterances:
        return node.chunk_short_utterances
    return tuple(None for _ in node.chunks)


def _node_attribution_contexts(
    node: PlanNode,
) -> tuple[tuple[AttributionContext, ...], ...]:
    if node.chunk_attribution_contexts:
        return node.chunk_attribution_contexts
    return tuple(() for _ in node.chunks)


def _node_repair_fingerprints(node: PlanNode) -> tuple[str | None, ...]:
    if node.chunk_repair_fingerprints:
        return node.chunk_repair_fingerprints
    return tuple(None for _ in node.chunks)


def _short_utterance_context(
    node: PlanNode,
    chunk_index: int,
    route: ChunkRoute,
    attribution_context: tuple[AttributionContext, ...],
) -> tuple[str | None, str | None]:
    previous = _neighbor_context(node, chunk_index, route, step=-1)
    following = _neighbor_context(node, chunk_index, route, step=1)
    before = tuple(
        item.text
        for item in attribution_context
        if item.position is AttributionContextPosition.BEFORE
    )
    after = tuple(
        item.text
        for item in attribution_context
        if item.position is AttributionContextPosition.AFTER
    )
    return (
        _join_context(previous, *before),
        _join_context(*after, following),
    )


def _join_context(*values: str | None) -> str | None:
    joined = " ".join(value.strip() for value in values if value and value.strip())
    return joined or None


def _neighbor_context(
    node: PlanNode,
    chunk_index: int,
    route: ChunkRoute,
    *,
    step: int,
) -> str | None:
    routes = node.chunk_routes
    candidate = chunk_index + step
    while 0 <= candidate < len(node.chunks):
        text = node.chunks[candidate]
        if node.pause_milliseconds(candidate) is not None:
            return None
        candidate_route = routes[candidate] if routes else route
        if (
            candidate_route.speaker == route.speaker
            and candidate_route.profile == route.profile
        ):
            return text
        candidate += step
    return None


def _short_utterance_fingerprint(
    request_digest: str,
    *,
    selection: str,
    language: str,
    recipes: tuple[CarrierRecipe, ...],
    generation_fingerprint: str,
    extraction_fingerprint: str,
    evaluation_fingerprint: str,
    aligner_fingerprint: str,
    phoneme_policy_fingerprint: str = "disabled",
) -> str:
    payload = {
        "version": 2,
        "request": request_digest,
        "selection": selection,
        "language": language,
        "generation": generation_fingerprint,
        "extraction": extraction_fingerprint,
        "evaluation": evaluation_fingerprint,
        "aligner": aligner_fingerprint,
        "phoneme_policy": phoneme_policy_fingerprint,
        "recipes": [
            {
                "index": recipe.candidate_index,
                "text_sha256": hashlib.sha256(recipe.text.encode()).hexdigest(),
                "template": recipe.template_id,
                "position": recipe.position.value,
                "natural": recipe.natural,
                "seed": recipe.seed,
            }
            for recipe in recipes
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _short_utterance_qa_directory(
    target: BuildTarget,
    node: PlanNode,
    *,
    index: int,
    fingerprint: str,
    word_count: int,
    manifest: AudiobookManifest,
) -> Path | None:
    policy = manifest.short_utterances
    requires_review = policy.require_review_for_one_word and word_count == 1
    if not (
        policy.keep_candidates
        or policy.failure is ShortUtteranceFailure.REVIEW
        or requires_review
    ):
        return None
    return (
        target.output_root
        / "qa"
        / "short-utterances"
        / node.chapter_id
        / f"chunk-{index:04d}-{fingerprint[:12]}"
    )


def _synthesis_sample_rate(
    profile: BackendProfile, requested_sample_rate: int | None
) -> int:
    if isinstance(profile.options, ChatterboxOptions):
        return 24_000
    return requested_sample_rate or 16_000


def _normalize_synthesis_chunks(
    node: PlanNode,
    chunk_paths: list[Path],
    *,
    preferred_sample_rate: int,
) -> tuple[int, int, int]:
    speech_paths = tuple(
        path
        for index, path in enumerate(chunk_paths)
        if node.pause_milliseconds(index) is None
    )
    return normalize_speech_wavs(
        speech_paths, preferred_sample_rate=preferred_sample_rate
    )


def normalize_speech_wavs(
    speech_paths: tuple[Path, ...], *, preferred_sample_rate: int
) -> tuple[int, int, int]:
    """Reconcile incompatible WAV formats before joining generated speech."""
    if not speech_paths:
        return 1, 2, preferred_sample_rate
    params = tuple(_wav_params(path) for path in speech_paths)
    if all(item == params[0] for item in params[1:]):
        return params[0]
    for path, shape in zip(speech_paths, params, strict=True):
        if shape == (1, 3, preferred_sample_rate):
            continue
        normalized = path.with_name(f"{path.stem}.normalized.wav")
        try:
            master_wav(
                path,
                normalized,
                sample_rate=preferred_sample_rate,
                normalize=False,
                overwrite=True,
            )
            normalized.replace(path)
        finally:
            normalized.unlink(missing_ok=True)
    normalized_params = tuple(_wav_params(path) for path in speech_paths)
    if any(item != normalized_params[0] for item in normalized_params[1:]):
        raise ArtifactError("Could not normalize synthesized WAV chunk formats")
    return normalized_params[0]


def _materialize_pause_chunks(
    node: PlanNode,
    chunk_paths: list[Path],
    params: tuple[int, int, int],
) -> None:
    channels, sample_width, sample_rate = params
    for index, path in enumerate(chunk_paths):
        pause = node.pause_milliseconds(index)
        if pause is not None:
            write_silence(
                path,
                pause,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
            )


def _wav_params(path: Path) -> tuple[int, int, int]:
    try:
        with wave.open(str(path), "rb") as source:
            if source.getnframes() < 1:
                raise ArtifactError(f"Synthesized WAV contains no frames: {path}")
            return (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
            )
    except (OSError, EOFError, wave.Error) as error:
        raise ArtifactError(
            f"Synthesized chunk is not a readable WAV: {path}"
        ) from error


def _node_boundaries(node: PlanNode) -> tuple[str, ...]:
    if node.chunk_boundaries:
        return node.chunk_boundaries
    return tuple("end" for _ in node.chunks)


def _incremental_affected_joins(
    manifest: AudiobookManifest,
    *,
    target: BuildTarget,
    node: PlanNode,
    cache_fingerprints: tuple[str | None, ...],
    join_parts: tuple[WavJoinPart, ...] = (),
) -> frozenset[int]:
    """Return only joins whose adjacency, audio, or boundary changed."""
    path = assembly_manifest_path(
        manifest.root,
        target=target.name,
        chapter_id=node.chapter_id,
    )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return frozenset(range(max(0, len(node.chunks) - 1)))
    values = raw.get("chunks") if isinstance(raw, dict) else None
    if not isinstance(values, list):
        return frozenset(range(max(0, len(node.chunks) - 1)))
    old_chunks = tuple(item for item in values if isinstance(item, dict))
    old_parts = {
        (
            left.get("id"),
            left.get("cache_fingerprint"),
            left.get("boundary"),
            right.get("id"),
            right.get("cache_fingerprint"),
        )
        for left, right in itertools.pairwise(old_chunks)
    }
    ids = _node_chunk_ids(node)
    boundaries = _node_boundaries(node)
    retimed = _retimed_joins(join_parts, ids, old_chunks)
    return retimed | frozenset(
        index
        for index in range(len(ids) - 1)
        if (
            ids[index],
            cache_fingerprints[index],
            boundaries[index],
            ids[index + 1],
            cache_fingerprints[index + 1],
        )
        not in old_parts
    )


def _retimed_joins(
    parts: tuple[WavJoinPart, ...],
    ids: tuple[str, ...],
    old: tuple[dict[str, object], ...],
) -> frozenset[int]:
    if not parts:
        return frozenset()
    prior = {chunk.get("id"): chunk for chunk in old}
    changed: set[int] = set()
    for i, timing in enumerate(wav_part_timings(parts)):
        previous = prior.get(ids[i], {})
        begin, end = previous.get("start_frame"), previous.get("end_frame")
        if previous.get("inserted_pause_after_frames") != timing.pause_after_frames:
            changed.add(i)
        if (
            isinstance(begin, int)
            and isinstance(end, int)
            and (end - begin != timing.end_frame - timing.start_frame)
        ):
            changed.update((i - 1, i))
    return frozenset(i for i in changed if 0 <= i < len(parts) - 1)


def _incremental_changed_chunks(
    manifest: AudiobookManifest,
    *,
    target: BuildTarget,
    node: PlanNode,
    cache_fingerprints: tuple[str | None, ...],
) -> frozenset[int]:
    """Return chunk indices whose identity or synthesized bytes changed."""
    path = assembly_manifest_path(
        manifest.root,
        target=target.name,
        chapter_id=node.chapter_id,
    )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return frozenset(range(len(node.chunks)))
    values = raw.get("chunks") if isinstance(raw, dict) else None
    if not isinstance(values, list):
        return frozenset(range(len(node.chunks)))
    prior = {
        item.get("id"): item.get("cache_fingerprint")
        for item in values
        if isinstance(item, dict)
    }
    return frozenset(
        index
        for index, (chunk_id, fingerprint) in enumerate(
            zip(_node_chunk_ids(node), cache_fingerprints, strict=True)
        )
        if prior.get(chunk_id) != fingerprint
    )


def _is_readable_wav(path: Path) -> bool:
    try:
        wav_duration_seconds(path)
    except ArtifactError:
        return False
    return True
