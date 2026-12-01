from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import math
import re
import shutil
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import cast

from yakbox._files import atomic_write_json, sha256_file
from yakbox.audio import (
    AudioQualityPolicy,
    assemble_m4b,
    inspect_audio,
)
from yakbox.audio.master import copy_audio
from yakbox.audiobook.artifacts import (
    ArtifactKind,
    ArtifactRecord,
    write_artifact_record,
)
from yakbox.audiobook.assembly_manifest import assembly_manifest_path
from yakbox.audiobook.backend import BackendSession, BuildSpeechSession, chunk_request
from yakbox.audiobook.backend import resolved_speech as _resolved_speech
from yakbox.audiobook.build_artifacts import STAGE_KINDS, PlanArtifacts
from yakbox.audiobook.cache import (
    _cache_request_metadata,
    cache_miss_reason,
)
from yakbox.audiobook.cache import cached_chunk as _cached_chunk
from yakbox.audiobook.cache import chunk_cache_paths as _chunk_cache_paths
from yakbox.audiobook.journal import (
    RunJournal,
    chapter_cache_lock,
    new_run_id,
    target_lock,
)
from yakbox.audiobook.manifest import (
    AudiobookManifest,
    BackendProfile,
    BuildTarget,
    ChatterboxOptions,
    FakeOptions,
    LogicalVoice,
)
from yakbox.audiobook.performance import write_performance_report
from yakbox.audiobook.planner import (
    BuildPlan,
    BuildStage,
    PauseChunk,
    PlanNode,
    plan_audiobook,
    profile_from_route,
    select_plan_chapters,
)
from yakbox.audiobook.planner import effective_chunk_ids as _node_chunk_ids
from yakbox.audiobook.sources import (
    NormalizedDocument,
    SpeechSegment,
    apply_pronunciations,
    normalize_manifest,
)
from yakbox.audiobook.stages import (
    encode_chapter,
    inspect_chapter,
    master_chapter,
    quality_policy,
    verify_chapter,
)
from yakbox.audiobook.synthesis import (
    ChunkSynthesisError,
    _node_repair_fingerprints,
    _node_routes,
    _node_short_utterances,
    planned_chunk_fingerprint,
    synthesize_chapter,
)
from yakbox.contracts import runtime_metadata, schema_uri
from yakbox.errors import (
    ArtifactError,
    BackendUnavailableError,
    BuildError,
    ValidationError,
    stable_error_code,
)
from yakbox.fingerprints import (
    backend_fingerprint,
    backend_versions,
    media_tool_fingerprint,
    media_tool_versions,
)
from yakbox.speech import (
    AudioFormat,
    HostedUsageSnapshot,
    HostedWorkEstimate,
    SpeechSynthesisRequest,
    TextToSpeechService,
)
from yakbox.speech.alignment import lexical_tokens
from yakbox.speech.chunking import CHATTERBOX_CHUNK_CHARACTERS, chunk_text
from yakbox.speech.short_utterances import ShortUtteranceStrategy

_STORAGE_BYTES_PER_CHARACTER = 16_000
_STORAGE_BYTES_PER_CHAPTER_FLOOR = 256 * 1024
_EXECUTION_STAGES = (
    BuildStage.SYNTHESIZE,
    BuildStage.MASTER,
    BuildStage.VERIFY_MANUSCRIPT,
    BuildStage.ENCODE_MP3,
    BuildStage.INSPECT,
)


@dataclass(frozen=True, slots=True)
class BuildChangeSummary:
    """Differences between a planned build and its most recent prior run."""

    previous_run_id: str | None
    previous_plan_fingerprint: str | None
    added_nodes: tuple[str, ...]
    removed_nodes: tuple[str, ...]
    changed_nodes: tuple[str, ...]
    unchanged_nodes: tuple[str, ...]
    reasons: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize plan changes and their reasons."""
        return {
            "previous_run_id": self.previous_run_id,
            "previous_plan_fingerprint": self.previous_plan_fingerprint,
            "added_nodes": list(self.added_nodes),
            "removed_nodes": list(self.removed_nodes),
            "changed_nodes": list(self.changed_nodes),
            "unchanged_nodes": list(self.unchanged_nodes),
            "reasons": dict(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class BuildPreflight:
    """Reuse, storage, and synthesis-work estimates computed before a build."""

    target: str
    profile: str
    planned_nodes: int
    reusable_nodes: int
    pending_nodes: int
    pending_chapters: int
    estimated_output_bytes: int
    available_bytes: int
    storage_budget_bytes: int | None
    hosted_work: HostedWorkEstimate | None
    reusable_node_ids: tuple[str, ...]
    change_summary: BuildChangeSummary
    from_stage: BuildStage = BuildStage.SYNTHESIZE
    through_stage: BuildStage = BuildStage.INSPECT
    short_utterance_chunks: int = 0
    maximum_short_utterance_generations: int = 0
    synthesis_chunks: int = 0
    reusable_synthesis_chunks: int = 0
    pending_synthesis_chunks: int = 0
    affected_join_count: int = 0
    estimated_synthesis_characters: int = 0
    estimated_model_loads: int = 0

    @property
    def storage_sufficient(self) -> bool:
        """Return whether free space and configured storage budget are sufficient."""
        within_free_space = self.estimated_output_bytes <= self.available_bytes
        within_budget = (
            self.storage_budget_bytes is None
            or self.estimated_output_bytes <= self.storage_budget_bytes
        )
        return within_free_space and within_budget

    def to_dict(self) -> dict[str, object]:
        """Serialize the preflight estimate and reuse summary."""
        return {
            "target": self.target,
            "profile": self.profile,
            "planned_nodes": self.planned_nodes,
            "reusable_nodes": self.reusable_nodes,
            "pending_nodes": self.pending_nodes,
            "pending_chapters": self.pending_chapters,
            "estimated_output_bytes": self.estimated_output_bytes,
            "available_bytes": self.available_bytes,
            "storage_budget_bytes": self.storage_budget_bytes,
            "storage_sufficient": self.storage_sufficient,
            "reusable_node_ids": list(self.reusable_node_ids),
            "hosted_work": (
                self.hosted_work.to_dict() if self.hosted_work is not None else None
            ),
            "change_summary": self.change_summary.to_dict(),
            "from_stage": self.from_stage.value,
            "through_stage": self.through_stage.value,
            "short_utterance_chunks": self.short_utterance_chunks,
            "maximum_short_utterance_generations": (
                self.maximum_short_utterance_generations
            ),
            "incremental_synthesis": {
                "chunks": self.synthesis_chunks,
                "reusable_chunks": self.reusable_synthesis_chunks,
                "pending_chunks": self.pending_synthesis_chunks,
                "affected_join_count": self.affected_join_count,
                "estimated_characters": self.estimated_synthesis_characters,
                "estimated_model_loads": self.estimated_model_loads,
            },
        }


@dataclass(frozen=True, slots=True)
class BuildResult:
    """Terminal outcome, artifacts, and usage evidence for an audiobook build."""

    schema_version: int
    run_id: str
    target: str
    status: BuildStatus
    plan_fingerprint: str
    artifacts: tuple[ArtifactRecord, ...]
    reused_nodes: tuple[str, ...]
    failed_nodes: tuple[str, ...]
    run_directory: Path
    hosted_usage: HostedUsageSnapshot | None
    preflight: BuildPreflight
    resumed: bool


@dataclass(frozen=True, slots=True)
class BuildProgress:
    """One stable progress event emitted while executing a build plan."""

    event: BuildProgressEvent
    node_id: str
    stage: BuildStage
    completed: int
    total: int
    reused: bool = False
    error: str | None = None


type BuildProgressCallback = Callable[[BuildProgress], None]


class BuildStatus(StrEnum):
    """Terminal or planned state of an audiobook build."""

    PLANNED = "planned"
    COMPLETE = "complete"
    FAILED = "failed"


class BuildProgressEvent(StrEnum):
    """Stable event names delivered to build progress callbacks."""

    STARTED = "started"
    REUSED = "reused"
    FAILED = "failed"
    COMPLETED = "completed"
    NOT_RUN = "not_run"


@dataclass(frozen=True, slots=True)
class BuildRequest:
    """Typed options for one audiobook build operation."""

    target_name: str = "default"
    profile_override: str | None = None
    chapter_selector: str | None = None
    dry_run: bool = False
    resume: bool = True
    from_stage: BuildStage | str | None = None
    through_stage: BuildStage | str | None = None


@dataclass(slots=True)
class _BuildProgressTracker:
    callback: BuildProgressCallback | None
    total: int
    completed: int = 0

    def emit(
        self,
        event: BuildProgressEvent,
        node: PlanNode,
        *,
        terminal: bool = False,
        reused: bool = False,
        error: str | None = None,
    ) -> None:
        if terminal:
            self.completed += 1
        if self.callback is None:
            return
        try:
            self.callback(
                BuildProgress(
                    event=event,
                    node_id=node.id,
                    stage=node.stage,
                    completed=self.completed,
                    total=self.total,
                    reused=reused,
                    error=error,
                )
            )
        except Exception:  # noqa: BLE001 - progress callbacks cannot fail a build
            return


@dataclass(frozen=True, slots=True)
class ReleaseCheck:
    """Release-readiness result with issues and expected delivery artifacts."""

    complete: bool
    issues: tuple[str, ...]
    master_wavs: tuple[Path, ...]
    delivery_mp3s: tuple[Path, ...]
    release_manifest: Path | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize release completeness and immutable evidence paths."""
        return {
            **runtime_metadata("audiobook-release-check"),
            "complete": self.complete,
            "issues": list(self.issues),
            "master_wavs": [str(path) for path in self.master_wavs],
            "delivery_mp3s": [str(path) for path in self.delivery_mp3s],
            "release_manifest": (
                str(self.release_manifest) if self.release_manifest else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ReleaseDiff:
    """Artifact and metadata differences between two immutable releases."""

    left_release_id: str
    right_release_id: str
    added_artifacts: tuple[str, ...]
    removed_artifacts: tuple[str, ...]
    changed_artifacts: tuple[str, ...]
    metadata_changes: tuple[str, ...]

    @property
    def identical(self) -> bool:
        """Return whether the two releases have no reported differences."""
        return not (
            self.added_artifacts
            or self.removed_artifacts
            or self.changed_artifacts
            or self.metadata_changes
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize added, removed, changed, and metadata differences."""
        return {
            "schema_version": 1,
            "left_release_id": self.left_release_id,
            "right_release_id": self.right_release_id,
            "identical": self.identical,
            "added_artifacts": list(self.added_artifacts),
            "removed_artifacts": list(self.removed_artifacts),
            "changed_artifacts": list(self.changed_artifacts),
            "metadata_changes": list(self.metadata_changes),
        }


def select_build_chapters(
    manifest: AudiobookManifest,
    *,
    selection: str,
    target_name: str = "default",
    profile_override: str | None = None,
    chapter_selector: str | None = None,
    since_release: Path | None = None,
    from_stage: BuildStage | str | None = None,
    through_stage: BuildStage | str | None = None,
) -> tuple[str, ...]:
    """Resolve changed, failed, or missing chapter selectors without mutation."""
    prepared = prepare_build(
        manifest,
        target_name=target_name,
        profile_override=profile_override,
        chapter_selector=chapter_selector,
        from_stage=from_stage,
        through_stage=through_stage,
    )
    return _selected_chapters(
        prepared, selection=selection, since_release=since_release
    )


def _selected_chapters(
    prepared: PreparedBuild, *, selection: str, since_release: Path | None
) -> tuple[str, ...]:
    manifest, target_name = prepared.manifest, prepared.target.name
    nodes, plan = prepared.nodes, prepared.plan
    node_ids: set[str]
    selection_preflight = prepared.preflight()
    reusable = set(selection_preflight.reusable_node_ids)
    if selection == "missing":
        node_ids = {node.id for node in nodes if node.id not in reusable}
    elif selection == "changed":
        if since_release is not None:
            release = _load_release_document(since_release)
            prior = _release_node_fingerprints(release)
            node_ids = {
                node.id for node in nodes if prior.get(node.id) != node.fingerprint
            }
        else:
            changes = _compare_to_previous_success(manifest, plan)
            node_ids = set(changes.added_nodes) | set(changes.changed_nodes)
    elif selection == "failed":
        node_ids = _latest_failed_node_ids(manifest.root, target_name)
    else:
        raise ValidationError(f"Unsupported build selection: {selection}")
    current_ids = {node.id for node in nodes}
    pending_ids = current_ids - reusable
    node_ids &= pending_ids
    return tuple(
        dict.fromkeys(node.chapter_id for node in nodes if node.id in node_ids)
    )


def explain_synthesis_chunk(
    manifest: AudiobookManifest,
    *,
    chunk_id: str,
    target_name: str = "default",
) -> dict[str, object]:
    """Explain the exact reusable audio identity and any cache miss."""
    document = normalize_manifest(manifest)
    plan = plan_audiobook(manifest, document, target_name=target_name)
    match = next(
        (
            (node, index)
            for node in plan.nodes
            if node.stage is BuildStage.SYNTHESIZE
            for index, candidate in enumerate(_node_chunk_ids(node))
            if candidate == chunk_id
        ),
        None,
    )
    if match is None:
        raise ValidationError(f"Unknown synthesis chunk ID: {chunk_id}")
    node, index = match
    chunk = node.chunks[index]
    route = _node_routes(node, manifest.profile(plan.profile))[index]
    if route.profile is None:
        raise ValidationError("Explicit pause chunks do not use the synthesis cache")
    profile = profile_from_route(manifest, route, manifest.profile(plan.profile))
    repair = _node_repair_fingerprints(node)[index]
    request = chunk_request(
        manifest,
        node.chapter_id,
        index=index,
        chunk_id=chunk_id,
        chunk=chunk,
        profile=profile,
    )
    expected = planned_chunk_fingerprint(
        manifest,
        node,
        index=index,
        request=request,
        route=route,
        default_profile=manifest.profile(plan.profile),
    )
    cache_path = _cached_chunk(manifest.root, expected)
    previous = _previous_assembly_chunk(
        manifest,
        target_name=target_name,
        chapter_id=node.chapter_id,
        chunk_id=chunk_id,
    )
    reasons = _cache_miss_reasons(
        manifest.root,
        expected=expected,
        request=request,
        previous=previous,
        repair=repair,
    )
    source = node.chunk_sources[index]
    return {
        "schema_version": 1,
        "chunk_id": chunk_id,
        "chapter_id": node.chapter_id,
        "text_sha256": hashlib.sha256(chunk.encode()).hexdigest(),
        "characters": len(chunk),
        "speaker": route.speaker,
        "profile": profile.name,
        "source": {
            "path": (
                source.path.relative_to(manifest.root).as_posix()
                if source.path.is_relative_to(manifest.root)
                else source.path.as_posix()
            ),
            "start_line": source.start_line,
            "end_line": source.end_line,
        },
        "status": (
            "approved_repair" if repair is not None else "hit" if cache_path else "miss"
        ),
        "expected_fingerprint": repair or expected,
        "cache_path": (
            cache_path.relative_to(manifest.root).as_posix() if cache_path else None
        ),
        "previous_fingerprint": (
            previous.get("cache_fingerprint") if previous is not None else None
        ),
        "reasons": list(reasons),
        "request": _cache_request_metadata(request),
    }


@dataclass(frozen=True, slots=True)
class _ExecutionOutcome:
    records: tuple[ArtifactRecord, ...]
    reused: tuple[str, ...]
    failed: tuple[str, ...]


def _execution_collections() -> tuple[list[ArtifactRecord], list[str], list[str]]:
    return [], [], []


async def build_audiobook(
    manifest: AudiobookManifest,
    *,
    target_name: str = "default",
    profile_override: str | None = None,
    chapter_selector: str | None = None,
    dry_run: bool = False,
    resume: bool = True,
    from_stage: BuildStage | str | None = None,
    through_stage: BuildStage | str | None = None,
    progress: BuildProgressCallback | None = None,
) -> BuildResult:
    """Execute a guarded, resumable audiobook build and return its durable result."""
    prepared = prepare_build(
        manifest,
        target_name=target_name,
        profile_override=profile_override,
        chapter_selector=chapter_selector,
        from_stage=from_stage,
        through_stage=through_stage,
    )
    return await execute_prepared(
        prepared, dry_run=dry_run, resume=resume, progress=progress
    )


async def execute_prepared(
    prepared: PreparedBuild,
    *,
    dry_run: bool,
    resume: bool,
    progress: BuildProgressCallback | None,
) -> BuildResult:
    manifest = prepared.manifest
    work = prepared.work()
    _validate_storage_preflight(work.report)
    lock = (
        nullcontext()
        if dry_run
        else target_lock(
            manifest.root / ".yakbox",
            prepared.target.name,
            output_root=prepared.target.output_root,
        )
    )
    with lock:
        return await _run_prepared(
            prepared, work, dry_run=dry_run, resume=resume, progress=progress
        )


async def _run_prepared(
    prepared: PreparedBuild,
    work: _BuildWork,
    *,
    dry_run: bool,
    resume: bool,
    progress: BuildProgressCallback | None,
) -> BuildResult:
    manifest, plan, target = prepared.manifest, prepared.plan, prepared.target
    target_name = target.name
    execution_nodes = prepared.nodes
    preflight = work.report
    _validate_stage_prerequisites(
        plan,
        execution_nodes,
        target=target,
    )
    resumed_run = (
        _find_resumable_run(manifest.root, target_name, plan.fingerprint)
        if resume
        else None
    )
    run_id = resumed_run.name if resumed_run is not None else new_run_id()
    run_directory = (
        resumed_run
        if resumed_run is not None
        else manifest.root / ".yakbox" / "runs" / run_id
    )
    if dry_run:
        return BuildResult(
            schema_version=1,
            run_id=run_id,
            target=target_name,
            status=BuildStatus.PLANNED,
            plan_fingerprint=plan.fingerprint,
            artifacts=(),
            reused_nodes=(),
            failed_nodes=(),
            run_directory=run_directory,
            hosted_usage=None,
            preflight=preflight,
            resumed=False,
        )
    artifacts, reused, failed = _execution_collections()
    service_failure: Exception | None = None
    progress_tracker = _BuildProgressTracker(progress, len(execution_nodes))
    run_directory.mkdir(parents=True, exist_ok=resumed_run is not None)
    if resumed_run is None:
        atomic_write_json(
            run_directory / "plan.json",
            {
                **prepared.plan_document(),
                "change_summary": preflight.change_summary.to_dict(),
                "preflight": preflight.to_dict(),
            },
            overwrite=False,
        )
    journal = RunJournal(run_directory / "journal.ndjson", run_id)
    if resumed_run is not None:
        journal.events()
        journal.append("run_resumed", fingerprint=plan.fingerprint)
    else:
        journal.append("run_started", fingerprint=plan.fingerprint)
    try:
        async with AsyncExitStack() as speech_stack:
            speech = BuildSpeechSession(
                BackendSession.for_profile(prepared.profile),
                manifest,
                run_directory / "logs" / "local-worker.log",
                speech_stack,
            )
            outcome = await _execute_node_chain(
                execution_nodes,
                plan=plan,
                document=prepared.document,
                manifest=manifest,
                run_id=run_id,
                speech=speech,
                journal=journal,
                media_semaphore=asyncio.Semaphore(target.media_concurrency),
                progress=progress_tracker,
                speech_nodes=work.speech_nodes,
            )
            artifacts.extend(outcome.records)
            reused.extend(outcome.reused)
            failed.extend(outcome.failed)
    except asyncio.CancelledError:
        journal.append(
            "run_interrupted",
            fingerprint=plan.fingerprint,
            error="build cancelled",
            usage=None,
        )
        raise
    except Exception as error:  # noqa: BLE001 - persist failure before propagating
        service_failure = error
    status = (
        BuildStatus.FAILED
        if failed or service_failure is not None
        else BuildStatus.COMPLETE
    )
    journal.append(
        f"run_{status.value}",
        fingerprint=plan.fingerprint,
        error=(
            f"{type(service_failure).__name__}: build service failed"
            if service_failure is not None
            else None
        ),
        usage=None,
    )
    write_performance_report(
        run_directory,
        journal=journal,
        plan=plan,
        whisper_cache_directory=manifest.whisper_qa.cache_directory,
        pending_synthesis_chunks=preflight.pending_synthesis_chunks,
        reusable_synthesis_chunks=preflight.reusable_synthesis_chunks,
        estimated_model_loads=preflight.estimated_model_loads,
    )
    result = BuildResult(
        schema_version=1,
        run_id=run_id,
        target=target_name,
        status=status,
        plan_fingerprint=plan.fingerprint,
        artifacts=tuple(artifacts),
        reused_nodes=tuple(reused),
        failed_nodes=tuple(failed),
        run_directory=run_directory,
        hosted_usage=None,
        preflight=preflight,
        resumed=resumed_run is not None,
    )
    atomic_write_json(run_directory / "run.json", _result_dict(result))
    if service_failure is not None:
        raise service_failure
    if failed:
        detail = _failed_node_detail(journal, failed[0])
        suffix = f": {detail}" if detail else ""
        raise BuildError(f"Build failed at {failed[0]}{suffix}; see {run_directory}")
    return result


async def run_audiobook_build(
    manifest: AudiobookManifest,
    request: BuildRequest,
    *,
    progress: BuildProgressCallback | None = None,
) -> BuildResult:
    """Run a build from a typed request while preserving the legacy call surface."""
    return await build_audiobook(
        manifest,
        target_name=request.target_name,
        profile_override=request.profile_override,
        chapter_selector=request.chapter_selector,
        dry_run=request.dry_run,
        resume=request.resume,
        from_stage=request.from_stage,
        through_stage=request.through_stage,
        progress=progress,
    )


@dataclass(frozen=True, slots=True)
class PreparedBuild:
    manifest: AudiobookManifest
    document: NormalizedDocument
    full_plan: BuildPlan
    plan: BuildPlan
    nodes: tuple[PlanNode, ...]
    from_stage: BuildStage
    through_stage: BuildStage
    profile: BackendProfile
    target: BuildTarget

    def preflight(self) -> BuildPreflight:
        return self.work().report

    def work(self) -> _BuildWork:
        return _preflight_for_plan(
            self.manifest,
            self.plan,
            self.profile,
            self.target,
            execution_nodes=self.nodes,
            from_stage=self.from_stage,
            through_stage=self.through_stage,
        )

    def select(
        self, selection: str, since_release: Path | None
    ) -> PreparedBuild | None:
        ids = _selected_chapters(self, selection=selection, since_release=since_release)
        if not ids:
            return None
        full = select_plan_chapters(
            self.full_plan, self.manifest, self.document, frozenset(ids)
        )
        plan, nodes, _, _ = _select_stages(
            full, from_stage=self.from_stage, through_stage=self.through_stage
        )
        return replace(self, full_plan=full, plan=plan, nodes=nodes)

    def plan_document(self) -> dict[str, object]:
        return {
            **self.plan.to_dict(root=self.manifest.root),
            "full_plan_fingerprint": self.full_plan.fingerprint,
            "execution": {
                "from_stage": self.from_stage.value,
                "through_stage": self.through_stage.value,
                "node_ids": [node.id for node in self.nodes],
            },
        }


def prepare_build(
    manifest: AudiobookManifest,
    *,
    target_name: str = "default",
    profile_override: str | None = None,
    chapter_selector: str | None = None,
    from_stage: BuildStage | str | None = None,
    through_stage: BuildStage | str | None = None,
) -> PreparedBuild:
    document = normalize_manifest(manifest)
    full_plan = plan_audiobook(
        manifest,
        document,
        target_name=target_name,
        profile_override=profile_override,
        chapter_selector=chapter_selector,
    )
    target = manifest.target(target_name)
    plan, nodes, start, end = _select_stages(
        full_plan,
        from_stage=from_stage or target.from_stage,
        through_stage=through_stage or target.through_stage,
    )
    return PreparedBuild(
        manifest,
        document,
        full_plan,
        plan,
        nodes,
        start,
        end,
        manifest.profile(plan.profile),
        target,
    )


def preflight_audiobook_build(
    manifest: AudiobookManifest,
    *,
    target_name: str = "default",
    profile_override: str | None = None,
    chapter_selector: str | None = None,
    from_stage: BuildStage | str | None = None,
    through_stage: BuildStage | str | None = None,
) -> BuildPreflight:
    """Resolve pending work and storage without loading a model or using a network."""

    return prepare_build(
        manifest,
        target_name=target_name,
        profile_override=profile_override,
        chapter_selector=chapter_selector,
        from_stage=from_stage,
        through_stage=through_stage,
    ).preflight()


async def _execute_node_chain(
    nodes: tuple[PlanNode, ...],
    *,
    plan: BuildPlan,
    document: NormalizedDocument,
    manifest: AudiobookManifest,
    run_id: str,
    speech: BuildSpeechSession,
    journal: RunJournal,
    media_semaphore: asyncio.Semaphore,
    progress: _BuildProgressTracker,
    speech_nodes: frozenset[str],
) -> _ExecutionOutcome:
    target = manifest.target(plan.target)
    records: list[ArtifactRecord] = []
    reused: list[str] = []
    artifacts = PlanArtifacts(plan, target.output_root)
    remaining_speech = set(speech_nodes)
    for node in nodes:
        remaining_speech.discard(node.id)
        existing = artifacts.reusable(node)
        if existing is not None:
            if not remaining_speech:
                await speech.release()
            expected_voices = _node_logical_voice_names(plan, node, manifest)
            if existing.logical_voices != expected_voices:
                existing = replace(existing, logical_voices=expected_voices)
                write_artifact_record(existing, root=target.output_root)
            records.append(existing)
            reused.append(node.id)
            journal.append(
                "node_reused",
                node_id=node.id,
                fingerprint=node.fingerprint,
                artifact_path=existing.path.relative_to(manifest.root).as_posix(),
                artifact_sha256=existing.sha256,
            )
            progress.emit(
                BuildProgressEvent.REUSED,
                node,
                terminal=True,
                reused=True,
            )
            continue
        journal.append("node_started", node_id=node.id, fingerprint=node.fingerprint)
        progress.emit(BuildProgressEvent.STARTED, node)
        if node.id in speech_nodes:
            await speech.get()
        try:
            record = await _execute_node(
                node,
                plan=plan,
                document=document,
                manifest=manifest,
                run_id=run_id,
                speech=speech,
                media_semaphore=media_semaphore,
                release_speech=speech.release if not remaining_speech else None,
                master_sha256=artifacts.master_digest(node),
            )
        except Exception as error:  # noqa: BLE001 - node boundary records safe failure
            detail = (
                str(error)
                if isinstance(error, ChunkSynthesisError)
                else stable_error_code(error)
            )
            journal.append(
                "node_failed",
                node_id=node.id,
                fingerprint=node.fingerprint,
                error=detail,
            )
            progress.emit(
                BuildProgressEvent.FAILED,
                node,
                terminal=True,
                error=detail,
            )
            return _ExecutionOutcome(tuple(records), tuple(reused), (node.id,))
        artifacts.remember_verified(node, record)
        records.append(record)
        journal.append(
            "node_completed",
            node_id=node.id,
            fingerprint=node.fingerprint,
            artifact_path=record.path.relative_to(manifest.root).as_posix(),
            artifact_sha256=record.sha256,
        )
        progress.emit(BuildProgressEvent.COMPLETED, node, terminal=True)
    return _ExecutionOutcome(tuple(records), tuple(reused), ())


async def audition_audiobook(
    manifest: AudiobookManifest,
    *,
    profiles: tuple[str, ...],
    target_name: str = "default",
    text: str | None = None,
    chapter_selector: str | None = None,
    matrix: tuple[str, ...] = (),
) -> tuple[ArtifactRecord, ...]:
    """Render bounded comparison samples for one or more backend profiles."""
    document = normalize_manifest(manifest)
    sample = (
        _audition_text(document, chapter_selector)
        if text is None
        else apply_pronunciations(text, manifest.pronunciations)
    )
    run_id = new_run_id()
    target = manifest.target(target_name)
    root = target.output_root / "auditions" / run_id
    records: list[ArtifactRecord] = []
    comparisons: list[dict[str, object]] = []
    variants = _audition_variants(manifest, profiles, matrix)
    services: dict[BackendSession, TextToSpeechService] = {}
    async with AsyncExitStack() as stack:
        for variant_name, profile, overrides in variants:
            (
                voice,
                sample_rate,
                project,
                use_hd,
                reference_audio,
                chatterbox,
            ) = _resolved_speech(profile, manifest)
            destination = root / f"{variant_name}.wav"
            service_key = BackendSession.for_profile(profile)
            service = services.get(service_key)
            if service is None:
                service = await stack.enter_async_context(
                    service_key.open(manifest, root / "logs" / "local-worker.log")
                )
                services[service_key] = service
            artifact = await service.synthesize_to_file(
                SpeechSynthesisRequest(
                    text=_preview_sample(sample, profile),
                    voice=voice,
                    backend=profile.backend,
                    profile=profile.name,
                    output_format=AudioFormat.WAV,
                    sample_rate=sample_rate,
                    project=project,
                    use_hd=use_hd,
                    reference_audio=reference_audio,
                    chatterbox=chatterbox,
                ),
                destination,
            )
            record = ArtifactRecord(
                schema_version=1,
                id=f"audition:{run_id}:{variant_name}",
                kind=ArtifactKind.AUDITION,
                path=artifact.path,
                sha256=artifact.sha256,
                size=artifact.bytes_written,
                fingerprint=artifact.sha256,
                target=target_name,
                run_id=run_id,
                protected=False,
                media_type="audio/wav",
                logical_voice=profile.voice,
                reference_audio_sha256=(
                    sha256_file(reference_audio) if reference_audio else None
                ),
                reference_rights_basis=manifest.voice(profile.voice).rights_basis,
                watermark_disclosure=_watermark_disclosure(profile),
            )
            write_artifact_record(record, root=target.output_root)
            records.append(record)
            comparisons.append(
                {
                    "variant": variant_name,
                    "profile": profile.name,
                    "backend": profile.backend,
                    "logical_voice": profile.voice,
                    "resolved_settings": {
                        "sample_rate": sample_rate,
                        "project": project,
                        "use_hd": use_hd,
                        "chatterbox": (
                            {
                                "cfg_weight": chatterbox.cfg_weight,
                                "exaggeration": chatterbox.exaggeration,
                                "seed": chatterbox.seed,
                            }
                            if chatterbox is not None
                            else None
                        ),
                        "matrix_overrides": overrides,
                        "reference_audio_sha256": (
                            sha256_file(reference_audio) if reference_audio else None
                        ),
                    },
                    "duration_seconds": artifact.duration_seconds,
                    "attempts": artifact.attempts,
                    "artifact": record.to_dict(root=manifest.root),
                    "persist_as": _audition_persist_snippet(
                        profile,
                        variant_name,
                        target_name,
                        overrides,
                    ),
                }
            )
    report_path = root / "audition.json"
    atomic_write_json(
        report_path,
        {
            **runtime_metadata("audiobook-audition"),
            "created_at": datetime.now(UTC).isoformat(),
            "input_text_sha256": hashlib.sha256(sample.encode()).hexdigest(),
            "input_token_count": len(lexical_tokens(sample)),
            "matrix": list(matrix),
            "profiles": [record.to_dict(root=manifest.root) for record in records],
            "comparisons": comparisons,
        },
    )
    write_artifact_record(
        ArtifactRecord(
            schema_version=1,
            id=f"audition:{run_id}:report",
            kind=ArtifactKind.REPORT,
            path=report_path.resolve(),
            sha256=sha256_file(report_path),
            size=report_path.stat().st_size,
            fingerprint=sha256_file(report_path),
            target=target_name,
            run_id=run_id,
            protected=False,
            dependencies=tuple(record.id for record in records),
            media_type="application/json",
        ),
        root=target.output_root,
    )
    return tuple(records)


def _audition_variants(
    manifest: AudiobookManifest,
    profiles: tuple[str, ...],
    matrix: tuple[str, ...],
) -> tuple[tuple[str, BackendProfile, dict[str, object]], ...]:
    if not profiles:
        raise ValidationError("At least one audition profile is required")
    axes = _matrix_axes(matrix)
    combinations = (
        tuple(itertools.product(*(values for _, values in axes))) if axes else ((),)
    )
    variants: list[tuple[str, BackendProfile, dict[str, object]]] = []
    names: set[str] = set()
    for profile_name in profiles:
        base = manifest.profile(profile_name)
        for combination in combinations:
            profile = base
            overrides: dict[str, object] = {}
            for (key, _), raw in zip(axes, combination, strict=True):
                profile, value = _override_audition_profile(profile, key, raw)
                overrides[key] = value
            suffix = "--".join(
                f"{_safe_name(key)}-{_safe_name(str(value))}"
                for key, value in sorted(overrides.items())
            )
            name = _safe_name(f"{profile_name}--{suffix}" if suffix else profile_name)
            if name in names:
                raise ValidationError(f"Audition matrix creates duplicate name: {name}")
            names.add(name)
            variants.append((name, profile, overrides))
    return tuple(variants)


def _matrix_axes(
    entries: tuple[str, ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    axes: dict[str, tuple[str, ...]] = {}
    for entry in entries:
        key, separator, raw_values = entry.partition("=")
        key = key.strip()
        values = tuple(value.strip() for value in raw_values.split(","))
        if not separator or not key or not values or any(not value for value in values):
            raise ValidationError(
                f"Invalid audition matrix {entry!r}; use KEY=VALUE[,VALUE...]"
            )
        if key in axes:
            raise ValidationError(f"Audition matrix axis {key!r} is repeated")
        axes[key] = values
    return tuple(sorted(axes.items()))


def _override_audition_profile(
    profile: BackendProfile,
    key: str,
    raw: str,
) -> tuple[BackendProfile, object]:
    options = profile.options
    if isinstance(options, FakeOptions) and key == "sample_rate":
        value = _positive_matrix_int(raw, key)
        return replace(profile, options=replace(options, sample_rate=value)), value
    if isinstance(options, ChatterboxOptions):
        if key in {"cfg_weight", "exaggeration"}:
            value = _finite_matrix_float(raw, key)
            updated = (
                replace(options, cfg_weight=value)
                if key == "cfg_weight"
                else replace(options, exaggeration=value)
            )
            return replace(profile, options=updated), value
        if key == "seed":
            value = _matrix_int(raw, key)
            return replace(profile, options=replace(options, seed=value)), value
        if key == "device":
            value = raw.casefold()
            if value not in {"auto", "cpu", "cuda", "mps"}:
                raise ValidationError(
                    "Audition matrix device must be auto, cpu, cuda, or mps"
                )
            return replace(profile, options=replace(options, device=value)), value
    raise ValidationError(
        f"Audition matrix setting {key!r} is not supported by "
        f"profile {profile.name!r} ({profile.backend})"
    )


def _positive_matrix_int(raw: str, key: str) -> int:
    value = _matrix_int(raw, key)
    if value <= 0:
        raise ValidationError(f"Audition matrix {key} must be positive")
    return value


def _matrix_int(raw: str, key: str) -> int:
    try:
        return int(raw)
    except ValueError as error:
        raise ValidationError(f"Audition matrix {key} must be an integer") from error


def _finite_matrix_float(raw: str, key: str) -> float:
    try:
        value = float(raw)
    except ValueError as error:
        raise ValidationError(f"Audition matrix {key} must be a number") from error
    if not math.isfinite(value):
        raise ValidationError(f"Audition matrix {key} must be finite")
    return value


def _audition_persist_snippet(
    profile: BackendProfile,
    variant_name: str,
    target_name: str,
    overrides: Mapping[str, object],
) -> str:
    if not overrides:
        return f'targets.{target_name}.profile = "{profile.name}"'
    values = "\n".join(
        f"{key} = {_toml_scalar(value)}" for key, value in sorted(overrides.items())
    )
    return (
        f"# Copy profiles.{profile.name} to profiles.{variant_name}, then apply:\n"
        f"{values}\n"
        f'targets.{target_name}.profile = "{variant_name}"'
    )


def _toml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return str(value).casefold()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


async def preview_audiobook(
    manifest: AudiobookManifest,
    *,
    target_name: str = "default",
    profile_override: str | None = None,
    text: str | None = None,
    chapter_selector: str | None = None,
) -> ArtifactRecord:
    """Render a bounded chapter/selection preview outside the production DAG."""

    document = normalize_manifest(manifest)
    sample = (
        _audition_text(document, chapter_selector)
        if text is None
        else apply_pronunciations(text, manifest.pronunciations)
    )
    if not sample.strip():
        raise BuildError("Preview text must not be empty")
    target = manifest.target(target_name)
    profile = manifest.profile(profile_override or target.profile)
    (
        voice,
        sample_rate,
        project,
        use_hd,
        reference_audio,
        chatterbox,
    ) = _resolved_speech(profile, manifest)
    run_id = new_run_id()
    root = target.output_root / "previews" / run_id
    destination = root / f"{profile.name}.wav"
    async with BackendSession.for_profile(profile).open(
        manifest, root / "logs" / "local-worker.log"
    ) as service:
        artifact = await service.synthesize_to_file(
            SpeechSynthesisRequest(
                text=_preview_sample(sample, profile),
                voice=voice,
                backend=profile.backend,
                profile=profile.name,
                output_format=AudioFormat.WAV,
                sample_rate=sample_rate,
                project=project,
                use_hd=use_hd,
                reference_audio=reference_audio,
                chatterbox=chatterbox,
            ),
            destination,
        )
    record = ArtifactRecord(
        schema_version=1,
        id=f"preview:{run_id}:{profile.name}",
        kind=ArtifactKind.PREVIEW,
        path=artifact.path,
        sha256=artifact.sha256,
        size=artifact.bytes_written,
        fingerprint=artifact.sha256,
        target=target_name,
        run_id=run_id,
        protected=False,
        media_type="audio/wav",
        logical_voice=profile.voice,
        reference_audio_sha256=(
            sha256_file(reference_audio) if reference_audio else None
        ),
        reference_rights_basis=manifest.voice(profile.voice).rights_basis,
        watermark_disclosure=_watermark_disclosure(profile),
    )
    write_artifact_record(record, root=target.output_root)
    return record


def check_release(
    manifest: AudiobookManifest,
    *,
    target_name: str = "default",
    write_manifest: bool = False,
) -> ReleaseCheck:
    """Validate release completeness and optionally publish immutable evidence."""
    target = manifest.target(target_name)
    lock = (
        target_lock(
            manifest.root / ".yakbox", target.name, output_root=target.output_root
        )
        if write_manifest
        else nullcontext()
    )
    with lock:
        return _check_release(
            prepare_build(manifest, target_name=target_name),
            write_manifest=write_manifest,
        )


def _check_release(prepared: PreparedBuild, *, write_manifest: bool) -> ReleaseCheck:
    manifest, document, plan, target = (
        prepared.manifest,
        prepared.document,
        prepared.full_plan,
        prepared.target,
    )
    target_name = target.name
    artifacts = PlanArtifacts(plan, target.output_root)
    expected = {node.output.resolve(): node for node in plan.nodes}
    release_voice = manifest.voice(manifest.profile(plan.profile).voice)
    release_voices = _plan_logical_voices(plan, manifest)
    masters = tuple(
        target.output_root / "mastered" / f"{chapter.id}.wav"
        for chapter in document.chapters
    )
    mp3s = tuple(
        target.output_root / "release" / "mp3" / f"{chapter.id}.mp3"
        for chapter in document.chapters
    )
    issues = [
        f"logical voice {voice.name!r} has release-ineligible "
        f"rights_basis {voice.rights_basis!r}"
        for voice in release_voices
        if voice.reference_audio is not None
        and voice.rights_basis
        not in {"owned", "licensed", "consented", "public_domain"}
    ]
    for path in (*masters, *mp3s):
        issues.extend(
            _release_artifact_issues(
                path,
                expected.get(path.resolve()),
                artifacts=artifacts,
                expected_voices=_node_logical_voice_names(
                    plan,
                    expected.get(path.resolve()),
                    manifest,
                ),
                quality=quality_policy(target),
            )
        )
    for node in plan.nodes:
        if node.stage is BuildStage.VERIFY_MANUSCRIPT:
            issues.extend(
                _release_verification_issues(
                    node,
                    artifacts=artifacts,
                    expected_voices=_node_logical_voice_names(plan, node, manifest),
                )
            )
    release_manifest: Path | None = None
    if not issues and write_manifest:
        release_id = new_run_id()
        masters, mp3s, release_manifest = _snapshot_release(
            manifest,
            document=document,
            plan=plan,
            target=target,
            target_name=target_name,
            release_id=release_id,
            masters=masters,
            mp3s=mp3s,
            release_voice=release_voice,
            release_voices=release_voices,
        )
    return ReleaseCheck(
        complete=not issues,
        issues=tuple(issues),
        master_wavs=masters,
        delivery_mp3s=mp3s,
        release_manifest=release_manifest,
    )


def _plan_logical_voices(
    plan: BuildPlan,
    manifest: AudiobookManifest,
) -> tuple[LogicalVoice, ...]:
    names: list[str] = []
    for node in plan.nodes:
        if node.stage is not BuildStage.SYNTHESIZE:
            continue
        for name in _node_logical_voice_names(plan, node, manifest):
            if name not in names:
                names.append(name)
    if not names:
        names.append(manifest.profile(plan.profile).voice)
    return tuple(manifest.voice(name) for name in names)


def _node_logical_voice_names(
    plan: BuildPlan,
    node: PlanNode | None,
    manifest: AudiobookManifest,
) -> tuple[str, ...]:
    if node is None:
        return ()
    synthesis = next(
        (
            candidate
            for candidate in plan.nodes
            if candidate.chapter_id == node.chapter_id
            and candidate.stage is BuildStage.SYNTHESIZE
        ),
        None,
    )
    names: list[str] = []
    for route in synthesis.chunk_routes if synthesis is not None else ():
        if route.profile is None:
            continue
        name = manifest.profile(route.profile).voice
        if name not in names:
            names.append(name)
    if not names:
        names.append(manifest.profile(plan.profile).voice)
    return tuple(names)


def diff_releases(left: Path, right: Path) -> ReleaseDiff:
    """Compare two immutable release manifests by artifact and metadata identity."""
    left_document = _load_release_document(left)
    right_document = _load_release_document(right)
    left_artifacts = _release_artifact_digests(left_document)
    right_artifacts = _release_artifact_digests(right_document)
    left_keys = set(left_artifacts)
    right_keys = set(right_artifacts)
    metadata_keys = (
        "book",
        "chapters",
        "voices",
        "target",
        "profile",
        "document_sha256",
        "plan_fingerprint",
        "runtime_fingerprints",
        "runtime_versions",
    )
    return ReleaseDiff(
        left_release_id=str(left_document.get("release_id", left.parent.name)),
        right_release_id=str(right_document.get("release_id", right.parent.name)),
        added_artifacts=tuple(sorted(right_keys - left_keys)),
        removed_artifacts=tuple(sorted(left_keys - right_keys)),
        changed_artifacts=tuple(
            sorted(
                key
                for key in left_keys & right_keys
                if left_artifacts[key] != right_artifacts[key]
            )
        ),
        metadata_changes=tuple(
            key
            for key in metadata_keys
            if left_document.get(key) != right_document.get(key)
        ),
    )


def _load_release_document(path: Path) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError(f"Cannot read release manifest {path}: {error}") from error
    if not isinstance(raw, dict) or not isinstance(raw.get("release_id"), str):
        raise ArtifactError(f"Invalid release manifest: {path}")
    return cast(dict[str, object], raw)


def _release_artifact_digests(document: Mapping[str, object]) -> dict[str, str]:
    result: dict[str, str] = {}
    for group in ("master_wavs", "delivery_mp3s"):
        values = document.get(group, [])
        if not isinstance(values, list):
            raise ArtifactError(f"Release manifest {group} must be an array")
        for value in values:
            if not isinstance(value, dict):
                raise ArtifactError(f"Release manifest {group} entry is invalid")
            path = value.get("path")
            digest = value.get("sha256")
            if not isinstance(path, str) or not isinstance(digest, str):
                raise ArtifactError(f"Release manifest {group} entry is incomplete")
            result[f"{group}/{Path(path).name}"] = digest
    return result


def _release_node_fingerprints(document: Mapping[str, object]) -> dict[str, str]:
    values = document.get("nodes")
    if not isinstance(values, list):
        raise ArtifactError(
            "Release manifest predates node fingerprints and cannot be used "
            "with --since"
        )
    result: dict[str, str] = {}
    for value in values:
        if not isinstance(value, dict):
            raise ArtifactError("Release manifest nodes entry is invalid")
        node_id = value.get("id")
        fingerprint = value.get("fingerprint")
        if not isinstance(node_id, str) or not isinstance(fingerprint, str):
            raise ArtifactError("Release manifest node fingerprint is incomplete")
        result[node_id] = fingerprint
    return result


def _snapshot_release(
    manifest: AudiobookManifest,
    *,
    document: NormalizedDocument,
    plan: BuildPlan,
    target: BuildTarget,
    target_name: str,
    release_id: str,
    masters: tuple[Path, ...],
    mp3s: tuple[Path, ...],
    release_voice: LogicalVoice,
    release_voices: tuple[LogicalVoice, ...],
) -> tuple[tuple[Path, ...], tuple[Path, ...], Path]:
    release_root = target.output_root / "release" / release_id
    _validate_release_storage(target, (*masters, *mp3s))
    snapshot_masters = tuple(release_root / "wav" / source.name for source in masters)
    snapshot_mp3s = tuple(release_root / "mp3" / source.name for source in mp3s)
    release_manifest = release_root / "release.json"
    profile = manifest.profile(plan.profile)
    try:
        for source, destination in zip(masters, snapshot_masters, strict=True):
            _copy_release_artifact(
                source,
                destination,
                target=target,
                target_name=target_name,
                release_id=release_id,
                media_type="audio/wav",
                dependency=f"{source.stem}:master",
                release_voice=release_voice,
                release_voices=release_voices,
                profile=profile,
            )
        for source, destination in zip(mp3s, snapshot_mp3s, strict=True):
            _copy_release_artifact(
                source,
                destination,
                target=target,
                target_name=target_name,
                release_id=release_id,
                media_type="audio/mpeg",
                dependency=f"{source.stem}:encode_mp3",
                release_voice=release_voice,
                release_voices=release_voices,
                profile=profile,
            )
        atomic_write_json(
            release_manifest,
            {
                **runtime_metadata("audiobook-release"),
                "release_id": release_id,
                "target": target_name,
                "profile": plan.profile,
                "plan_fingerprint": plan.fingerprint,
                "document_sha256": plan.document_sha256,
                "runtime_fingerprints": {
                    "backend": backend_fingerprint(profile),
                    "media_tools": media_tool_fingerprint(),
                },
                "runtime_versions": {
                    "backend": backend_versions(profile),
                    "media_tools": media_tool_versions(),
                },
                "book": {
                    "title": manifest.book.title,
                    "subtitle": manifest.book.subtitle,
                    "author": manifest.book.author,
                    "narrator": manifest.book.narrator,
                    "language": manifest.book.language,
                    "copyright": manifest.book.copyright,
                    "publisher": manifest.book.publisher,
                    "genre": manifest.book.genre,
                    "series": manifest.book.series,
                    "series_position": manifest.book.series_position,
                    "isbn": manifest.book.isbn,
                    "publication_date": manifest.book.publication_date,
                    "cover_sha256": (
                        sha256_file(manifest.book.cover)
                        if manifest.book.cover is not None
                        else None
                    ),
                },
                "chapters": [
                    {
                        "id": chapter.id,
                        "title": chapter.title,
                        "order": chapter.order,
                    }
                    for chapter in document.chapters
                ],
                "nodes": [
                    {
                        "id": node.id,
                        "stage": node.stage.value,
                        "chapter_id": node.chapter_id,
                        "fingerprint": node.fingerprint,
                    }
                    for node in plan.nodes
                ],
                "voices": [
                    {
                        "name": voice.name,
                        "rights_basis": voice.rights_basis,
                        "reference_audio_sha256": (
                            sha256_file(voice.reference_audio)
                            if voice.reference_audio
                            else None
                        ),
                    }
                    for voice in manifest.voices
                ],
                "master_wavs": [
                    {
                        "path": path.relative_to(target.output_root).as_posix(),
                        "sha256": sha256_file(path),
                    }
                    for path in snapshot_masters
                ],
                "delivery_mp3s": [
                    {
                        "path": path.relative_to(target.output_root).as_posix(),
                        "sha256": sha256_file(path),
                    }
                    for path in snapshot_mp3s
                ],
            },
            overwrite=False,
        )
        release_digest = sha256_file(release_manifest)
        write_artifact_record(
            ArtifactRecord(
                schema_version=1,
                id=f"{target_name}:release:{release_id}:manifest",
                kind=ArtifactKind.RELEASE,
                path=release_manifest.resolve(),
                sha256=release_digest,
                size=release_manifest.stat().st_size,
                fingerprint=release_digest,
                target=target_name,
                run_id=release_id,
                protected=True,
                dependencies=(
                    *(f"{path.stem}:master" for path in masters),
                    *(f"{path.stem}:encode_mp3" for path in mp3s),
                ),
                media_type="application/json",
                logical_voice=release_voice.name,
                logical_voices=tuple(voice.name for voice in release_voices),
                reference_audio_sha256=(
                    sha256_file(release_voice.reference_audio)
                    if release_voice.reference_audio
                    else None
                ),
                reference_rights_basis=release_voice.rights_basis,
                watermark_disclosure=_watermark_disclosure(profile),
            ),
            root=target.output_root,
        )
    except Exception:
        if release_root.exists():
            shutil.rmtree(release_root)
        raise
    return snapshot_masters, snapshot_mp3s, release_manifest


def _validate_release_storage(
    target: BuildTarget,
    sources: tuple[Path, ...],
) -> None:
    required = sum(path.stat().st_size for path in sources)
    available = shutil.disk_usage(target.output_root).free
    if required > available:
        raise ArtifactError(
            f"Release snapshot requires {required} bytes but only {available} are free"
        )
    if target.storage_budget_bytes is None:
        return
    existing = sum(
        path.stat().st_size for path in target.output_root.rglob("*") if path.is_file()
    )
    if existing + required > target.storage_budget_bytes:
        raise ArtifactError(
            "Release snapshot would exceed target storage_budget_bytes "
            f"({target.storage_budget_bytes})"
        )


def _copy_release_artifact(
    source: Path,
    destination: Path,
    *,
    target: BuildTarget,
    target_name: str,
    release_id: str,
    media_type: str,
    dependency: str,
    release_voice: LogicalVoice,
    release_voices: tuple[LogicalVoice, ...],
    profile: BackendProfile,
) -> None:
    copy_audio(source, destination)
    digest = sha256_file(destination)
    write_artifact_record(
        ArtifactRecord(
            schema_version=1,
            id=f"{target_name}:release:{release_id}:{destination.parent.name}:"
            f"{destination.stem}",
            kind=ArtifactKind.RELEASE,
            path=destination.resolve(),
            sha256=digest,
            size=destination.stat().st_size,
            fingerprint=digest,
            target=target_name,
            run_id=release_id,
            protected=True,
            dependencies=(dependency,),
            media_type=media_type,
            logical_voice=release_voice.name,
            logical_voices=tuple(voice.name for voice in release_voices),
            reference_audio_sha256=(
                sha256_file(release_voice.reference_audio)
                if release_voice.reference_audio
                else None
            ),
            reference_rights_basis=release_voice.rights_basis,
            watermark_disclosure=_watermark_disclosure(profile),
        ),
        root=target.output_root,
    )


def _release_artifact_issues(
    path: Path,
    planned: PlanNode | None,
    *,
    artifacts: PlanArtifacts,
    expected_voices: tuple[str, ...],
    quality: AudioQualityPolicy,
) -> tuple[str, ...]:
    metadata = path.with_suffix(f"{path.suffix}.artifact.json")
    if not path.is_file() or not metadata.is_file():
        return (f"missing release artifact or manifest: {path}",)
    try:
        record = artifacts.read(path)
    except ArtifactError, OSError:
        return (f"invalid artifact manifest: {metadata}",)

    issues: list[str] = []
    if planned is None or not artifacts.matches(record, planned):
        issues.append(f"stale or unplanned release artifact: {path}")
    if _release_sidecar_voices(record) != expected_voices:
        issues.append(f"mixed logical voice in release artifact: {path}")
    if issue := _release_file_integrity_issue(record, path):
        issues.append(issue)
        return tuple(issues)
    if planned is not None:
        artifacts.remember_verified(planned, record)
    try:
        inspection = inspect_audio(path, quality=quality)
    except (ArtifactError, BackendUnavailableError) as error:
        issues.append(f"cannot inspect release artifact {path}: {error}")
        return tuple(issues)
    expected_format = "wav" if path.suffix.casefold() == ".wav" else "mp3"
    if not inspection.valid or expected_format not in inspection.format_name:
        issues.append(f"release artifact has invalid {expected_format} media: {path}")
    return tuple(issues)


def _release_verification_issues(
    node: PlanNode,
    *,
    artifacts: PlanArtifacts,
    expected_voices: tuple[str, ...],
) -> tuple[str, ...]:
    path = node.output
    metadata = path.with_suffix(f"{path.suffix}.artifact.json")
    if not path.is_file() or not metadata.is_file():
        return (f"missing manuscript verification artifact: {path}",)
    try:
        report = _load_json_object(path, "manuscript verification")
        record = artifacts.read(path)
    except ArtifactError, BuildError, OSError:
        return (f"invalid manuscript verification artifact: {path}",)
    issues: list[str] = []
    if report.get("accepted") is not True:
        issues.append(f"manuscript verification did not pass: {path}")
    if not artifacts.matches(record, node):
        issues.append(f"stale manuscript verification artifact: {path}")
    if _release_sidecar_voices(record) != expected_voices:
        issues.append(f"mixed logical voice in verification artifact: {path}")
    if issue := _release_file_integrity_issue(record, path):
        issues.append(f"verification {issue}")
    return tuple(issues)


def _release_sidecar_voices(record: ArtifactRecord) -> tuple[str, ...]:
    return record.logical_voices or (
        (record.logical_voice,) if record.logical_voice else ()
    )


def _release_file_integrity_issue(record: ArtifactRecord, path: Path) -> str | None:
    try:
        if sha256_file(path) != record.sha256:
            return f"digest mismatch: {path}"
        if path.stat().st_size != record.size:
            return f"size mismatch: {path}"
    except OSError:
        return f"cannot read artifact: {path}"
    return None


def assemble_release(
    manifest: AudiobookManifest, *, target_name: str = "default"
) -> Path:
    """Assemble the configured M4B output for a completed build target."""
    target = manifest.target(target_name)
    with target_lock(
        manifest.root / ".yakbox", target.name, output_root=target.output_root
    ):
        return _assemble_release(prepare_build(manifest, target_name=target_name))


def _assemble_release(prepared: PreparedBuild) -> Path:
    manifest, document, plan, target = (
        prepared.manifest,
        prepared.document,
        prepared.full_plan,
        prepared.target,
    )
    target_name = target.name
    check = _check_release(prepared, write_manifest=False)
    if not check.complete:
        raise BuildError(
            "Cannot assemble incomplete release: " + "; ".join(check.issues)
        )
    if not target.m4b:
        raise BuildError("M4B assembly is not enabled for this target")
    release_voices = _plan_logical_voices(plan, manifest)
    assembly_id = new_run_id()
    destination = (
        target.output_root
        / "release"
        / assembly_id
        / f"{_safe_name(manifest.book.title)}.m4b"
    )
    chapter_titles = tuple(chapter.title for chapter in document.chapters)
    assemble_m4b(
        check.master_wavs,
        destination,
        title=manifest.book.title,
        author=manifest.book.author,
        narrator=manifest.book.narrator,
        subtitle=manifest.book.subtitle,
        genre=manifest.book.genre,
        publisher=manifest.book.publisher,
        copyright=manifest.book.copyright,
        language=manifest.book.language,
        date=manifest.book.publication_date,
        series=manifest.book.series,
        series_position=manifest.book.series_position,
        cover=manifest.book.cover,
        chapter_titles=chapter_titles,
        bitrate=target.m4b_bitrate,
    )
    record = ArtifactRecord(
        schema_version=1,
        id=f"{target_name}:release:{assembly_id}:m4b",
        kind=ArtifactKind.RELEASE,
        path=destination.resolve(),
        sha256=sha256_file(destination),
        size=destination.stat().st_size,
        fingerprint=_assembly_fingerprint(
            check.master_wavs, chapter_titles, manifest, target
        ),
        target=target_name,
        run_id=assembly_id,
        protected=True,
        dependencies=tuple(f"{path.stem}:master" for path in check.master_wavs),
        media_type="audio/mp4",
        logical_voice=manifest.profile(plan.profile).voice,
        logical_voices=tuple(voice.name for voice in release_voices),
        reference_rights_basis=manifest.voice(
            manifest.profile(plan.profile).voice
        ).rights_basis,
        watermark_disclosure=_watermark_disclosure(manifest.profile(plan.profile)),
    )
    write_artifact_record(record, root=target.output_root)
    return destination


async def _execute_node(
    node: PlanNode,
    *,
    plan: BuildPlan,
    document: NormalizedDocument,
    manifest: AudiobookManifest,
    run_id: str,
    speech: BuildSpeechSession,
    media_semaphore: asyncio.Semaphore,
    release_speech: Callable[[], Awaitable[None]] | None,
    master_sha256: str | None,
) -> ArtifactRecord:
    target = manifest.target(plan.target)
    profile = manifest.profile(plan.profile)
    logical_voice = manifest.voice(profile.voice)
    logical_voices = _node_logical_voice_names(plan, node, manifest)
    if node.stage is BuildStage.SYNTHESIZE:
        async with chapter_cache_lock(manifest.root):
            await synthesize_chapter(
                node,
                profile,
                target,
                manifest,
                speech,
                media_semaphore=media_semaphore,
                release_speech=release_speech,
            )
        media_type = "audio/wav"
    elif node.stage is BuildStage.MASTER:
        await master_chapter(node, plan, target, media_semaphore)
        media_type = "audio/wav"
    elif node.stage is BuildStage.VERIFY_MANUSCRIPT:
        await verify_chapter(node, plan, document, manifest)
        media_type = "application/json"
    elif node.stage is BuildStage.ENCODE_MP3:
        await encode_chapter(
            node,
            plan,
            document,
            manifest,
            target=target,
            media_semaphore=media_semaphore,
        )
        media_type = "audio/mpeg"
    elif node.stage is BuildStage.INSPECT:
        await inspect_chapter(node, plan, target, media_semaphore)
        media_type = "application/json"
    else:
        raise BuildError(f"Unsupported build stage: {node.stage}")
    record = ArtifactRecord(
        schema_version=1,
        id=node.id,
        kind=STAGE_KINDS[node.stage],
        path=node.output.resolve(),
        sha256=sha256_file(node.output),
        size=node.output.stat().st_size,
        fingerprint=node.fingerprint,
        target=plan.target,
        run_id=run_id,
        protected=False,
        master_sha256=master_sha256,
        dependencies=node.dependencies,
        media_type=media_type,
        logical_voice=profile.voice,
        logical_voices=logical_voices,
        reference_audio_sha256=(
            sha256_file(logical_voice.reference_audio)
            if logical_voice.reference_audio
            else None
        ),
        reference_rights_basis=logical_voice.rights_basis,
        watermark_disclosure=_watermark_disclosure(profile),
    )
    write_artifact_record(record, root=target.output_root)
    return record


def _watermark_disclosure(profile: BackendProfile) -> str:
    if isinstance(profile.options, ChatterboxOptions):
        return (
            "Yakbox adds no watermark; local Chatterbox embeds its upstream "
            "PerTh watermark"
        )
    return "No Yakbox watermark is added"


def _previous_assembly_chunk(
    manifest: AudiobookManifest,
    *,
    target_name: str,
    chapter_id: str,
    chunk_id: str,
) -> dict[str, object] | None:
    path = assembly_manifest_path(
        manifest.root,
        target=target_name,
        chapter_id=chapter_id,
    )
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    chunks = raw.get("chunks") if isinstance(raw, dict) else None
    if not isinstance(chunks, list):
        return None
    return next(
        (
            item
            for item in chunks
            if isinstance(item, dict) and item.get("id") == chunk_id
        ),
        None,
    )


def _cache_miss_reasons(
    workspace: Path,
    *,
    expected: str,
    request: SpeechSynthesisRequest,
    previous: dict[str, object] | None,
    repair: str | None,
) -> tuple[str, ...]:
    audio, metadata = _chunk_cache_paths(workspace, expected)
    issue = cache_miss_reason(audio, metadata, expected)
    if repair is not None or issue is None:
        return ()
    if issue != "cache_entry_missing":
        reasons = ("cache_entry_invalid", issue)
    elif previous is None:
        reasons = ("not_previously_assembled",)
    else:
        reasons = _prior_cache_difference(
            workspace,
            expected=expected,
            request=request,
            previous=previous,
        )
    return reasons


def _prior_cache_difference(
    workspace: Path,
    *,
    expected: str,
    request: SpeechSynthesisRequest,
    previous: dict[str, object],
) -> tuple[str, ...]:
    prior = previous.get("cache_fingerprint")
    if not isinstance(prior, str):
        return ("previous_chunk_had_no_cache_entry",)
    if prior == expected:
        return ("cache_entry_missing",)
    _, metadata = _chunk_cache_paths(workspace, prior)
    try:
        raw = json.loads(metadata.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return ("fingerprint_changed", "prior_metadata_unavailable")
    prior_request = raw.get("request") if isinstance(raw, dict) else None
    current_request = _cache_request_metadata(request)
    if not isinstance(prior_request, dict):
        return ("fingerprint_changed", "prior_request_metadata_unavailable")
    prior_values = cast(dict[str, object], prior_request)
    changed = tuple(
        f"{key}_changed"
        for key in sorted(set(prior_values) | set(current_request))
        if prior_values.get(key) != current_request.get(key)
    )
    return changed or ("context_or_qa_policy_changed",)


def _audition_text(document: NormalizedDocument, chapter_selector: str | None) -> str:
    for chapter in document.chapters:
        if chapter_selector and (
            chapter_selector not in {chapter.id, str(chapter.order)}
            and chapter_selector.casefold() not in chapter.title.casefold()
        ):
            continue
        return " ".join(
            segment.text
            for segment in chapter.segments
            if isinstance(segment, SpeechSegment)
        )
    raise BuildError("No chapter is available for audition")


def _preview_sample(text: str, profile: BackendProfile) -> str:
    maximum = (
        CHATTERBOX_CHUNK_CHARACTERS
        if isinstance(profile.options, ChatterboxOptions)
        else 1_000
    )
    chunks = chunk_text(text, maximum)
    if not chunks:
        raise BuildError("Preview text must not be empty")
    return chunks[0]


@dataclass(frozen=True, slots=True)
class _BuildWork:
    report: BuildPreflight
    speech_nodes: frozenset[str]


def _preflight_for_plan(
    manifest: AudiobookManifest,
    plan: BuildPlan,
    profile: BackendProfile,
    target: BuildTarget,
    *,
    execution_nodes: tuple[PlanNode, ...] | None = None,
    from_stage: BuildStage = BuildStage.SYNTHESIZE,
    through_stage: BuildStage = BuildStage.INSPECT,
) -> _BuildWork:
    selected = execution_nodes if execution_nodes is not None else plan.nodes
    artifacts = PlanArtifacts(plan, target.output_root)
    reusable = {node.id for node in selected if artifacts.reusable(node) is not None}
    pending = tuple(node for node in selected if node.id not in reusable)
    pending_chapter_ids = {node.chapter_id for node in pending}
    synthesis_nodes = tuple(
        node for node in pending if node.stage is BuildStage.SYNTHESIZE
    )
    cache_analysis = _analyze_synthesis_cache(
        manifest,
        profile,
        synthesis_nodes,
    )
    texts = cache_analysis.texts
    chapter_characters = {
        node.chapter_id: sum(
            len(chunk)
            for index, chunk in enumerate(node.chunks)
            if node.pause_milliseconds(index) is None
        )
        for node in plan.nodes
        if node.stage is BuildStage.SYNTHESIZE
        and node.chapter_id in pending_chapter_ids
    }
    estimated_output_bytes = sum(
        max(
            _STORAGE_BYTES_PER_CHAPTER_FLOOR,
            characters * _STORAGE_BYTES_PER_CHARACTER,
        )
        for characters in chapter_characters.values()
    )
    short_utterance_chunks = (
        sum(
            marker is not None
            for node in synthesis_nodes
            for marker in _node_short_utterances(node)
        )
        if manifest.short_utterances.strategy is ShortUtteranceStrategy.CONTEXT_EXTRACT
        else 0
    )
    storage_path = _nearest_existing_parent(target.output_root)
    report = BuildPreflight(
        target=plan.target,
        profile=plan.profile,
        planned_nodes=len(selected),
        reusable_nodes=len(reusable),
        pending_nodes=len(pending),
        pending_chapters=len(pending_chapter_ids),
        estimated_output_bytes=estimated_output_bytes,
        available_bytes=shutil.disk_usage(storage_path).free,
        storage_budget_bytes=target.storage_budget_bytes,
        hosted_work=None,
        reusable_node_ids=tuple(sorted(reusable)),
        change_summary=_compare_to_previous_success(manifest, plan),
        from_stage=from_stage,
        through_stage=through_stage,
        short_utterance_chunks=short_utterance_chunks,
        maximum_short_utterance_generations=(
            short_utterance_chunks * manifest.short_utterances.candidate_count
        ),
        synthesis_chunks=cache_analysis.total_chunks,
        reusable_synthesis_chunks=cache_analysis.reusable_chunks,
        pending_synthesis_chunks=cache_analysis.pending_chunks,
        affected_join_count=cache_analysis.affected_join_count,
        estimated_synthesis_characters=sum(len(text) for text in texts),
        estimated_model_loads=(
            1 if texts and isinstance(profile.options, ChatterboxOptions) else 0
        ),
    )
    return _BuildWork(report, cache_analysis.speech_nodes)


@dataclass(frozen=True, slots=True)
class _SynthesisCacheAnalysis:
    speech_nodes: frozenset[str]
    texts: tuple[str, ...]
    total_chunks: int
    reusable_chunks: int
    pending_chunks: int
    affected_join_count: int


def _analyze_synthesis_cache(
    manifest: AudiobookManifest,
    profile: BackendProfile,
    nodes: tuple[PlanNode, ...],
) -> _SynthesisCacheAnalysis:
    texts: list[str] = []
    total = 0
    speech_nodes: set[str] = set()
    dirty_indices: dict[str, set[int]] = {}
    for node in nodes:
        for index, part in enumerate(node.iter_parts(), start=1):
            if isinstance(part, PauseChunk):
                continue
            chunk_id, chunk, route, repair_fingerprint = (
                part.id,
                part.text,
                part.route,
                part.repair,
            )
            total += 1
            if repair_fingerprint is not None:
                dirty_indices.setdefault(node.id, set()).add(index - 1)
                continue
            routed_profile = profile_from_route(manifest, route, profile)
            request = chunk_request(
                manifest,
                node.chapter_id,
                index=index - 1,
                chunk_id=chunk_id,
                chunk=chunk,
                profile=routed_profile,
            )
            expected = planned_chunk_fingerprint(
                manifest,
                node,
                index=index - 1,
                request=request,
                route=route,
                default_profile=profile,
            )
            if (
                _cached_chunk(
                    manifest.root,
                    expected,
                )
                is None
            ):
                speech_nodes.add(node.id)
                texts.append(chunk)
                dirty_indices.setdefault(node.id, set()).add(index - 1)
    affected = sum(
        len(
            {
                join
                for index in indices
                for join in (index - 1, index)
                if 0 <= join < len(node.chunks) - 1
            }
        )
        for node in nodes
        if (indices := dirty_indices.get(node.id)) is not None
    )
    return _SynthesisCacheAnalysis(
        speech_nodes=frozenset(speech_nodes),
        texts=tuple(texts),
        total_chunks=total,
        reusable_chunks=total - len(texts),
        pending_chunks=len(texts),
        affected_join_count=affected,
    )


def _uncached_synthesis_texts(
    manifest: AudiobookManifest,
    profile: BackendProfile,
    nodes: tuple[PlanNode, ...],
) -> tuple[str, ...]:
    """Return synthesis text for compatibility with earlier cache-analysis callers."""
    return _analyze_synthesis_cache(manifest, profile, nodes).texts


def _select_stages(
    plan: BuildPlan,
    *,
    from_stage: BuildStage | str | None,
    through_stage: BuildStage | str | None,
) -> tuple[BuildPlan, tuple[PlanNode, ...], BuildStage, BuildStage]:
    start = _build_stage(from_stage, BuildStage.SYNTHESIZE)
    end = _build_stage(through_stage, BuildStage.INSPECT)
    start_index = _EXECUTION_STAGES.index(start)
    end_index = _EXECUTION_STAGES.index(end)
    if start_index > end_index:
        raise ValidationError(f"Build stage {start.value!r} comes after {end.value!r}")
    stages = frozenset(_EXECUTION_STAGES[start_index : end_index + 1])
    selected = tuple(node for node in plan.nodes if node.stage in stages)
    if start is BuildStage.SYNTHESIZE and end is BuildStage.INSPECT:
        return plan, selected, start, end
    fingerprint = hashlib.sha256(
        f"{plan.fingerprint}\0{start.value}\0{end.value}".encode()
    ).hexdigest()
    effective = BuildPlan(
        schema_version=plan.schema_version,
        target=plan.target,
        profile=plan.profile,
        document_sha256=plan.document_sha256,
        fingerprint=fingerprint,
        nodes=plan.nodes,
        complete_document=plan.complete_document,
        attribution_findings=plan.attribution_findings,
    )
    return effective, selected, start, end


def _build_stage(
    value: BuildStage | str | None,
    default: BuildStage,
) -> BuildStage:
    if value is None:
        return default
    try:
        stage = value if isinstance(value, BuildStage) else BuildStage(value)
    except ValueError as error:
        choices = ", ".join(item.value for item in _EXECUTION_STAGES)
        raise ValidationError(
            f"Unknown build stage {value!r}; choose {choices}"
        ) from error
    if stage not in _EXECUTION_STAGES:
        raise ValidationError(
            f"Build stage {stage.value!r} cannot be executed directly"
        )
    return stage


def _validate_stage_prerequisites(
    plan: BuildPlan,
    execution_nodes: tuple[PlanNode, ...],
    *,
    target: BuildTarget,
) -> None:
    artifacts = PlanArtifacts(plan, target.output_root)
    selected_ids = {node.id for node in execution_nodes}
    planned = {node.id: node for node in plan.nodes}
    missing: list[str] = []
    for node in execution_nodes:
        for dependency in node.dependencies:
            if dependency in selected_ids:
                continue
            prerequisite = planned.get(dependency)
            if prerequisite is None or artifacts.reusable(prerequisite) is None:
                missing.append(f"{node.id} requires verified {dependency}")
    if missing:
        raise BuildError(
            "Stage-bounded build prerequisites are unavailable: " + "; ".join(missing)
        )


def _nearest_existing_parent(path: Path) -> Path:
    current = path.resolve()
    while not current.exists():
        parent = current.parent
        if parent == current:
            raise BuildError(f"Cannot locate a filesystem for output path: {path}")
        current = parent
    return current


def _validate_storage_preflight(preflight: BuildPreflight) -> None:
    if preflight.estimated_output_bytes > preflight.available_bytes:
        raise BuildError(
            "Insufficient free disk space before synthesis: approximately "
            f"{preflight.estimated_output_bytes} byte(s) are required but "
            f"{preflight.available_bytes} are available"
        )
    if (
        preflight.storage_budget_bytes is not None
        and preflight.estimated_output_bytes > preflight.storage_budget_bytes
    ):
        raise BuildError(
            "Planned output exceeds the target storage budget: approximately "
            f"{preflight.estimated_output_bytes} byte(s) are required but the "
            f"budget is {preflight.storage_budget_bytes}"
        )


def _compare_to_previous_success(
    manifest: AudiobookManifest,
    plan: BuildPlan,
) -> BuildChangeSummary:
    current = {
        node.id: {
            "fingerprint": node.fingerprint,
            "stage": node.stage.value,
        }
        for node in plan.nodes
    }
    previous = _latest_successful_plan(
        manifest.root,
        plan.target,
        complete_document=plan.complete_document,
        current_node_ids=frozenset(current),
    )
    if previous is None:
        added = tuple(sorted(current))
        return BuildChangeSummary(
            previous_run_id=None,
            previous_plan_fingerprint=None,
            added_nodes=added,
            removed_nodes=(),
            changed_nodes=(),
            unchanged_nodes=(),
            reasons=tuple((node, "no previous successful run") for node in added),
        )
    previous_run_id, previous_plan = previous
    prior_nodes = _serialized_plan_nodes(previous_plan)
    current_ids = set(current)
    prior_ids = set(prior_nodes)
    added = tuple(sorted(current_ids - prior_ids))
    removed = tuple(sorted(prior_ids - current_ids))
    shared = current_ids & prior_ids
    changed = tuple(
        sorted(
            node
            for node in shared
            if current[node]["fingerprint"] != prior_nodes[node]["fingerprint"]
        )
    )
    unchanged = tuple(sorted(shared - set(changed)))
    reasons = [(node, "new planned node") for node in added]
    reasons.extend(
        (
            node,
            _change_reason(
                current[node],
                plan,
                previous_plan,
            ),
        )
        for node in changed
    )
    return BuildChangeSummary(
        previous_run_id=previous_run_id,
        previous_plan_fingerprint=_string_value(previous_plan.get("fingerprint")),
        added_nodes=added,
        removed_nodes=removed,
        changed_nodes=changed,
        unchanged_nodes=unchanged,
        reasons=tuple(reasons),
    )


def _latest_successful_plan(
    workspace: Path,
    target: str,
    *,
    complete_document: bool,
    current_node_ids: frozenset[str],
) -> tuple[str, dict[str, object]] | None:
    runs = workspace.resolve() / ".yakbox" / "runs"
    if not runs.exists():
        return None
    directories = sorted(
        (path for path in runs.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    for directory in directories:
        summary_path = directory / "run.json"
        plan_path = directory / "plan.json"
        if not summary_path.is_file() or not plan_path.is_file():
            continue
        summary = _load_json_object(summary_path, "prior run")
        if summary.get("schema_version") != 1:
            raise BuildError(f"Unsupported prior run summary: {summary_path}")
        if summary.get("status") != "complete" or summary.get("target") != target:
            continue
        previous_plan = _load_json_object(plan_path, "prior run plan")
        if (
            previous_plan.get("$schema") != schema_uri("audiobook-plan")
            or previous_plan.get("schema_version") != 1
        ):
            raise BuildError(f"Unsupported prior run plan: {plan_path}")
        prior_complete = previous_plan.get("complete_document", True)
        if complete_document and prior_complete is not True:
            continue
        if not complete_document:
            prior_ids = set(_serialized_plan_nodes(previous_plan))
            if not current_node_ids.issubset(prior_ids):
                continue
        return directory.name, previous_plan
    return None


def _serialized_plan_nodes(
    plan: dict[str, object],
) -> dict[str, dict[str, object]]:
    raw_nodes = plan.get("nodes")
    if not isinstance(raw_nodes, list):
        raise BuildError("Prior run plan has no valid node list")
    result: dict[str, dict[str, object]] = {}
    for item in raw_nodes:
        if not isinstance(item, dict):
            raise BuildError("Prior run plan contains an invalid node")
        node_id = item.get("id")
        fingerprint = item.get("fingerprint")
        if not isinstance(node_id, str) or not isinstance(fingerprint, str):
            raise BuildError("Prior run plan contains an invalid node identity")
        result[node_id] = {
            "fingerprint": fingerprint,
            "stage": item.get("stage"),
        }
    return result


def _change_reason(
    node: Mapping[str, object],
    current_plan: BuildPlan,
    previous_plan: dict[str, object],
) -> str:
    if previous_plan.get("profile") != current_plan.profile:
        return "resolved backend profile changed"
    if previous_plan.get("document_sha256") != current_plan.document_sha256:
        return "normalized source or pronunciation input changed"
    return f"{node.get('stage', 'stage')} settings or dependency changed"


def _string_value(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _find_resumable_run(
    workspace: Path,
    target: str,
    plan_fingerprint: str,
) -> Path | None:
    runs = workspace.resolve() / ".yakbox" / "runs"
    if not runs.exists():
        return None
    for directory in sorted(
        (path for path in runs.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    ):
        plan_path = directory / "plan.json"
        if not plan_path.is_file():
            continue
        prior_plan = _load_json_object(plan_path, "prior run plan")
        if (
            prior_plan.get("$schema") != schema_uri("audiobook-plan")
            or prior_plan.get("schema_version") != 1
        ):
            raise BuildError(f"Unsupported prior run plan: {plan_path}")
        if (
            prior_plan.get("target") != target
            or prior_plan.get("fingerprint") != plan_fingerprint
        ):
            continue
        summary = directory / "run.json"
        if not summary.exists():
            return directory
        result = _load_json_object(summary, "prior run")
        if result.get("schema_version") != 1:
            raise BuildError(f"Unsupported prior run summary: {summary}")
        if result.get("status") != "complete":
            return directory
    return None


def _latest_failed_node_ids(
    workspace: Path,
    target: str,
) -> set[str]:
    runs = workspace.resolve() / ".yakbox" / "runs"
    if not runs.exists():
        return set()
    for directory in sorted(
        (path for path in runs.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    ):
        plan_path = directory / "plan.json"
        journal_path = directory / "journal.ndjson"
        if not plan_path.is_file() or not journal_path.is_file():
            continue
        plan = _load_json_object(plan_path, "prior run plan")
        if plan.get("target") != target:
            continue
        failed = _failed_node_ids(journal_path)
        if failed:
            return failed
    return set()


def _failed_node_ids(journal_path: Path) -> set[str]:
    try:
        lines = journal_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise BuildError(f"Cannot read run journal {journal_path}: {error}") from error
    failed: set[str] = set()
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            break
        if not isinstance(event, dict) or not isinstance(
            node_id := event.get("node_id"), str
        ):
            continue
        name = event.get("event")
        if name == "node_failed":
            failed.add(node_id)
        elif name in ("node_completed", "node_reused"):
            failed.discard(node_id)
    return failed


def _load_json_object(path: Path, description: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BuildError(f"Cannot inspect {description} {path}") from error
    if not isinstance(value, dict):
        raise BuildError(f"Invalid {description}: {path}")
    return value


def _result_dict(result: BuildResult) -> dict[str, object]:
    return {
        **runtime_metadata("audiobook-run"),
        "run_id": result.run_id,
        "target": result.target,
        "status": result.status,
        "plan_fingerprint": result.plan_fingerprint,
        "artifacts": [str(item.path) for item in result.artifacts],
        "reused_nodes": list(result.reused_nodes),
        "failed_nodes": list(result.failed_nodes),
        "hosted_usage": _usage_dict(result.hosted_usage),
        "preflight": result.preflight.to_dict(),
        "resumed": result.resumed,
        "performance_report": (
            str(result.run_directory / "performance.json")
            if (result.run_directory / "performance.json").is_file()
            else None
        ),
    }


def _usage_dict(snapshot: HostedUsageSnapshot | None) -> dict[str, object] | None:
    if snapshot is None:
        return None
    return {
        "logical_items": snapshot.logical_items,
        "provider_attempts": snapshot.provider_attempts,
        "submitted_characters": snapshot.submitted_characters,
        "estimated_spend": (
            str(snapshot.estimated_spend)
            if snapshot.estimated_spend is not None
            else None
        ),
        "currency": str(snapshot.currency) if snapshot.currency is not None else None,
        "ambiguous_attempts": snapshot.ambiguous_attempts,
        "basis": "estimate" if snapshot.estimated_spend is not None else "usage_only",
    }


def _failed_node_detail(journal: RunJournal, node_id: str) -> str | None:
    for event in reversed(journal.events()):
        if event.get("event") == "node_failed" and event.get("node_id") == node_id:
            detail = event.get("error")
            if isinstance(detail, str):
                return detail[:512]
    return None


def _safe_name(value: str) -> str:
    return re.sub(r"[^\w-]+", "-", value.casefold()).strip("-") or "audiobook"


def _assembly_fingerprint(
    chapters: tuple[Path, ...],
    chapter_titles: tuple[str, ...],
    manifest: AudiobookManifest,
    target: BuildTarget,
) -> str:
    digest = hashlib.sha256(b"audiobook-m4b-v3")
    for chapter in chapters:
        digest.update(bytes.fromhex(sha256_file(chapter)))
    metadata = {
        "book": {
            "title": manifest.book.title,
            "subtitle": manifest.book.subtitle,
            "author": manifest.book.author,
            "narrator": manifest.book.narrator,
            "language": manifest.book.language,
            "copyright": manifest.book.copyright,
            "publisher": manifest.book.publisher,
            "genre": manifest.book.genre,
            "series": manifest.book.series,
            "series_position": manifest.book.series_position,
            "publication_date": manifest.book.publication_date,
            "cover_sha256": (
                sha256_file(manifest.book.cover)
                if manifest.book.cover is not None
                else None
            ),
        },
        "bitrate": target.m4b_bitrate,
        "chapter_titles": chapter_titles,
        "media_runtime": media_tool_fingerprint(),
    }
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    return digest.hexdigest()
