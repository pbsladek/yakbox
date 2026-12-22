from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from difflib import get_close_matches
from enum import StrEnum
from pathlib import Path

from yakbox._files import sha256_file
from yakbox.audio.master import DEFAULT_MASTERING_LUFS, DEFAULT_MASTERING_TRUE_PEAK_DBFS
from yakbox.audiobook.backend import (
    chunk_request,
    phoneme_policy_fingerprint,
    render_fingerprint,
)
from yakbox.audiobook.chapter_cues import chapter_cue_identity, chapter_voice_mix
from yakbox.audiobook.manifest import (
    AudiobookManifest,
    BackendProfile,
    BuildTarget,
    ChatterboxOptions,
    Drama3Options,
)
from yakbox.audiobook.repairs import load_approved_repairs
from yakbox.audiobook.sources import (
    CHATTERBOX_CHUNK_CHARACTERS,
    DIALOGUE_QUOTE_PATTERN,
    AttributionContext,
    Chapter,
    ChunkBoundary,
    NormalizedDocument,
    Pause,
    SourceLocation,
    SpeechSegment,
    normalize_manifest,
    plan_text_chunks,
)
from yakbox.contracts import runtime_metadata
from yakbox.errors import ValidationError
from yakbox.fingerprints import media_tool_fingerprint
from yakbox.speech._turbo_contract import CHUNK_CHARACTERS
from yakbox.speech.short_utterances import classify_short_utterance


class BuildStage(StrEnum):
    SYNTHESIZE = "synthesize"
    MASTER = "master"
    VERIFY_MANUSCRIPT = "verify_manuscript"
    ENCODE_MP3 = "encode_mp3"
    INSPECT = "inspect"
    RELEASE = "release"


@dataclass(frozen=True, slots=True)
class ChunkRoute:
    """Resolved speaker, profile, and performance settings for one chunk."""

    speaker: str | None
    profile: str | None
    cfg_weight: float | None = None
    exaggeration: float | None = None
    seed: int | None = None

    @classmethod
    def from_profile(cls, speaker: str, profile: BackendProfile) -> ChunkRoute:
        """Capture the effective synthesis controls for a routed speaker."""
        options = profile.options
        if isinstance(options, ChatterboxOptions):
            return cls(
                speaker=speaker,
                profile=profile.name,
                cfg_weight=options.cfg_weight,
                exaggeration=options.exaggeration,
                seed=options.seed,
            )
        return cls(speaker=speaker, profile=profile.name)


@dataclass(frozen=True, slots=True)
class AttributionFinding:
    """Source-located suggestion for improving spoken speaker attribution."""

    code: str
    speaker: str
    message: str
    suggestion: str
    source: SourceLocation

    def to_dict(self, *, root: Path | None = None) -> dict[str, object]:
        """Serialize one attribution suggestion without including source text."""
        path = self.source.path
        path_value = (
            path.relative_to(root).as_posix()
            if root is not None and path.is_relative_to(root)
            else path.as_posix()
        )
        return {
            "code": self.code,
            "speaker": self.speaker,
            "message": self.message,
            "suggestion": self.suggestion,
            "source": {
                "path": path_value,
                "start_line": self.source.start_line,
                "end_line": self.source.end_line,
            },
        }


@dataclass(frozen=True, slots=True)
class ShortUtteranceMarker:
    """Privacy-safe planning evidence for one risky speech chunk."""

    word_count: int
    reason: str
    policy_fingerprint: str
    generation_fingerprint: str
    extraction_fingerprint: str
    evaluation_fingerprint: str


@dataclass(frozen=True, slots=True)
class PlanNode:
    """Fingerprint-addressed unit of work in an audiobook build graph."""

    id: str
    stage: BuildStage
    chapter_id: str
    fingerprint: str
    dependencies: tuple[str, ...]
    output: Path
    chunks: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    chunk_sources: tuple[SourceLocation, ...] = ()
    chunk_boundaries: tuple[str, ...] = ()
    chunk_routes: tuple[ChunkRoute, ...] = ()
    chunk_short_utterances: tuple[ShortUtteranceMarker | None, ...] = ()
    chunk_attribution_contexts: tuple[tuple[AttributionContext, ...], ...] = ()
    chunk_repair_fingerprints: tuple[str | None, ...] = ()

    _parts: tuple[SpeechChunk | PauseChunk, ...] = field(
        default=(), init=False, compare=False, repr=False
    )

    def iter_parts(self) -> Iterator[SpeechChunk | PauseChunk]:
        """Iterate typed chunks for rendering, including v1 SDK-constructed nodes."""
        if self._parts:
            yield from self._parts
            return
        for index, identity in enumerate(effective_chunk_ids(self)):
            source = self.chunk_sources[index] if self.chunk_sources else None
            if (milliseconds := self.pause_milliseconds(index)) is not None:
                yield PauseChunk(identity, milliseconds, source)
            else:
                yield SpeechChunk(
                    identity,
                    self.chunks[index],
                    source,
                    self.chunk_boundaries[index]
                    if self.chunk_boundaries
                    else ChunkBoundary.END.value,
                    self.chunk_routes[index]
                    if self.chunk_routes
                    else ChunkRoute(None, None),
                    self.chunk_short_utterances[index]
                    if self.chunk_short_utterances
                    else None,
                    self.chunk_attribution_contexts[index]
                    if self.chunk_attribution_contexts
                    else (),
                    self.chunk_repair_fingerprints[index]
                    if self.chunk_repair_fingerprints
                    else None,
                    None,
                )

    def pause_milliseconds(self, index: int) -> int | None:
        """Return the duration in milliseconds for a pause at this index."""
        if self._parts:
            part = self._parts[index]
            return part.milliseconds if isinstance(part, PauseChunk) else None
        if (
            self.chunk_boundaries
            and self.chunk_boundaries[index] != ChunkBoundary.EXPLICIT_PAUSE.value
        ):
            return None
        match = re.fullmatch(r"__YAKBOX_PAUSE_MS=(\d+)__", self.chunks[index])
        return int(match[1]) if match else None


@dataclass(frozen=True, slots=True)
class SpeechChunk:
    id: str
    text: str
    source: SourceLocation | None
    boundary: str
    route: ChunkRoute
    short: ShortUtteranceMarker | None
    contexts: tuple[AttributionContext, ...]
    repair: str | None
    request_fingerprint: str | None
    gap_after_ms: int | None = None


@dataclass(frozen=True, slots=True)
class PauseChunk:
    id: str
    milliseconds: int
    source: SourceLocation | None

    @property
    def text(self) -> str:
        return f"__YAKBOX_PAUSE_MS={self.milliseconds}__"


@dataclass(frozen=True, slots=True)
class BuildPlan:
    """Deterministic dependency graph for producing one audiobook target."""

    schema_version: int
    target: str
    profile: str
    document_sha256: str
    fingerprint: str
    nodes: tuple[PlanNode, ...]
    complete_document: bool = True
    attribution_findings: tuple[AttributionFinding, ...] = ()

    def to_dict(self, *, root: Path | None = None) -> dict[str, object]:
        """Serialize the plan using its versioned JSON contract."""

        def path_value(path: Path) -> str:
            if root is not None and path.is_relative_to(root):
                return path.relative_to(root).as_posix()
            return path.as_posix()

        return {
            **runtime_metadata("audiobook-plan"),
            "target": self.target,
            "profile": self.profile,
            "document_sha256": self.document_sha256,
            "fingerprint": self.fingerprint,
            "complete_document": self.complete_document,
            "attribution_findings": [
                item.to_dict(root=root) for item in self.attribution_findings
            ],
            "nodes": [
                {
                    "id": node.id,
                    "stage": node.stage.value,
                    "chapter_id": node.chapter_id,
                    "fingerprint": node.fingerprint,
                    "dependencies": list(node.dependencies),
                    "output": path_value(node.output),
                    "chunks": [
                        _chunk_document(part, root=root) for part in node.iter_parts()
                    ],
                }
                for node in self.nodes
            ],
        }


def _chunk_document(
    part: SpeechChunk | PauseChunk, *, root: Path | None
) -> dict[str, object]:
    speech = part if isinstance(part, SpeechChunk) else None
    route = speech.route if speech is not None else ChunkRoute(None, None)
    result: dict[str, object] = {
        "sha256": hashlib.sha256(part.text.encode()).hexdigest(),
        "id": part.id,
        "characters": len(part.text),
        "boundary": speech.boundary if speech else ChunkBoundary.EXPLICIT_PAUSE.value,
        "speaker": route.speaker,
        "profile": route.profile,
        "performance": {
            "cfg_weight": route.cfg_weight,
            "exaggeration": route.exaggeration,
            "seed": route.seed,
        }
        if route.profile is not None
        else None,
        "short_utterance": asdict(speech.short) if speech and speech.short else None,
        "repair_fingerprint": speech.repair if speech else None,
        "attribution_context": [
            {
                "kind": item.kind.value,
                "position": item.position.value,
                "sha256": hashlib.sha256(item.text.encode()).hexdigest(),
            }
            for item in (speech.contexts if speech else ())
        ],
    }
    if part.source is not None:
        path = part.source.path
        if root is not None and path.is_relative_to(root):
            path = path.relative_to(root)
        result["source"] = {
            "path": path.as_posix(),
            "start_line": part.source.start_line,
            "end_line": part.source.end_line,
        }
    return result


def plan_audiobook(
    manifest: AudiobookManifest,
    document: NormalizedDocument,
    *,
    target_name: str = "default",
    profile_override: str | None = None,
    chapter_selector: str | None = None,
) -> BuildPlan:
    """Create a deterministic build graph without model, network, or file writes."""
    target = manifest.target(target_name)
    if (document.single_voice, document.spoken_locale) != (
        target.single_voice,
        target.spoken_locale,
    ):
        document = normalize_manifest(manifest, target_name=target_name)
    profile = (
        manifest.profile(profile_override or target.profile)
        if target.single_voice
        else _primary_profile(manifest, target.profile, profile_override)
    )
    _validate_edition_chapters(document, profile)
    chapters, chapter_keys = (
        select_chapters(document.chapters, chapter_selector),
        _stable_chapter_keys(document, workspace=manifest.root),
    )
    attribution_findings = (
        ()
        if target.single_voice
        else _attribution_findings(manifest, chapters, profile)
    )
    _validate_attribution_policy(manifest, attribution_findings)
    media_runtime = media_tool_fingerprint()
    book = target.book_metadata(manifest.book)
    book_payload = json.dumps(
        {
            "title": book.title,
            "subtitle": book.subtitle,
            "author": book.author,
            "narrator": book.narrator,
            "language": book.language,
            "copyright": book.copyright,
            "publisher": book.publisher,
            "genre": book.genre,
            "series": book.series,
            "series_position": book.series_position,
            "isbn": book.isbn,
            "publication_date": book.publication_date,
            "cover_sha256": (
                sha256_file(book.cover) if book.cover is not None else None
            ),
        },
        sort_keys=True,
    )
    approved = {
        (repair.chunk_id, repair.text_sha256, repair.profile): repair.fingerprint
        for repair in load_approved_repairs(manifest.root, target.name)
    }
    nodes: list[PlanNode] = []
    for chapter in chapters:
        synthesis = _synthesis_node(
            manifest,
            target,
            profile,
            chapter,
            chapter_key=chapter_keys[chapter.id],
            approved=approved,
        )
        nodes.append(synthesis)
        synth_id = synthesis.id
        synthesis_fingerprint = synthesis.fingerprint
        master_fingerprint = _fingerprint(
            "master-v2",
            synthesis_fingerprint,
            str(target.wav_sample_rate),
            str(target.mastering),
            media_runtime,
            *_custom_mastering_identity(target),
            *chapter_cue_identity(manifest, chapter, synthesis.chunk_sources),
            *chapter_voice_mix(
                manifest,
                target,
                tuple(route.speaker for route in synthesis.chunk_routes),
            ).identity(),
            *(
                (f"pcm:{target.wav_bit_depth}",)
                if target.wav_bit_depth is not None
                else ()
            ),
        )
        master_id = f"{chapter.id}:master"
        master_output = target.output_root / "mastered" / f"{chapter.id}.wav"
        nodes.append(
            PlanNode(
                id=master_id,
                stage=BuildStage.MASTER,
                chapter_id=chapter.id,
                fingerprint=master_fingerprint,
                dependencies=(synth_id,),
                output=master_output,
            )
        )
        delivery_dependency, delivery_fingerprint = _append_verification_node(
            nodes,
            manifest,
            target=target,
            chapter=chapter,
            master_id=master_id,
            master_fingerprint=master_fingerprint,
        )
        mp3_fingerprint = _fingerprint(
            "mp3-v3",
            delivery_fingerprint,
            target.mp3_bitrate
            if target.mp3_quality is None
            else f"vbr:{target.mp3_quality}",
            chapter.title,
            str(chapter.order),
            str(len(document.chapters)),
            book_payload,
            *(("subtitle-tag-v1",) if book.subtitle is not None else ()),
            media_runtime,
        )
        mp3_id = f"{chapter.id}:encode_mp3"
        mp3_output = target.output_root / "release" / "mp3" / f"{chapter.id}.mp3"
        nodes.append(
            PlanNode(
                id=mp3_id,
                stage=BuildStage.ENCODE_MP3,
                chapter_id=chapter.id,
                fingerprint=mp3_fingerprint,
                dependencies=(delivery_dependency,),
                output=mp3_output,
            )
        )
        nodes.append(
            PlanNode(
                id=f"{chapter.id}:inspect",
                stage=BuildStage.INSPECT,
                chapter_id=chapter.id,
                fingerprint=_fingerprint(
                    "inspect-v3",
                    mp3_fingerprint,
                    media_runtime,
                    str(target.quality_min_lufs),
                    str(target.quality_max_lufs),
                    str(target.quality_max_true_peak_dbfs),
                    str(target.quality_max_leading_silence_seconds),
                    str(target.quality_max_trailing_silence_seconds),
                ),
                dependencies=(master_id, mp3_id),
                output=target.output_root / "reports" / f"{chapter.id}.inspection.json",
            )
        )
    return _chapter_plan(
        manifest,
        document,
        target.name,
        profile.name,
        tuple(nodes),
        attribution_findings=attribution_findings,
        complete_document=chapter_selector is None,
    )


def _custom_mastering_identity(target: BuildTarget) -> tuple[str, ...]:
    levels = (target.mastering_lufs, target.mastering_true_peak_dbfs)
    if not target.mastering or levels == (
        DEFAULT_MASTERING_LUFS,
        DEFAULT_MASTERING_TRUE_PEAK_DBFS,
    ):
        return ()
    return tuple(f"{level:g}" for level in levels)


def select_plan_chapters(
    plan: BuildPlan,
    manifest: AudiobookManifest,
    document: NormalizedDocument,
    ids: frozenset[str],
) -> BuildPlan:
    chapters = tuple(chapter for chapter in document.chapters if chapter.id in ids)
    findings = (
        ()
        if manifest.target(plan.target).single_voice
        else _attribution_findings(manifest, chapters, manifest.profile(plan.profile))
    )
    return _chapter_plan(
        manifest,
        document,
        plan.target,
        plan.profile,
        tuple(node for node in plan.nodes if node.chapter_id in ids),
        attribution_findings=findings,
        complete_document=False,
    )


def _chapter_plan(
    manifest: AudiobookManifest,
    document: NormalizedDocument,
    target_name: str,
    profile_name: str,
    nodes: tuple[PlanNode, ...],
    *,
    attribution_findings: tuple[AttributionFinding, ...],
    complete_document: bool,
) -> BuildPlan:
    return BuildPlan(
        schema_version=1,
        target=target_name,
        profile=profile_name,
        document_sha256=document.sha256,
        fingerprint=_fingerprint(
            "audiobook-plan-v1",
            manifest.target(target_name).book_metadata(manifest.book).title,
            target_name,
            profile_name,
            document.sha256,
            *(node.fingerprint for node in nodes),
        ),
        nodes=nodes,
        complete_document=complete_document,
        attribution_findings=attribution_findings,
    )


def _append_verification_node(
    nodes: list[PlanNode],
    manifest: AudiobookManifest,
    *,
    target: BuildTarget,
    chapter: Chapter,
    master_id: str,
    master_fingerprint: str,
) -> tuple[str, str]:
    if not manifest.whisper_qa.chapter_verification:
        return master_id, master_fingerprint
    verification_id = f"{chapter.id}:verify_manuscript"
    fingerprint = _fingerprint(
        "verify-manuscript-v3",
        master_fingerprint,
        manifest.book.language,
        json.dumps(manifest.whisper_qa.manuscript_aliases),
        manifest.short_utterances.alignment_backend,
        manifest.short_utterances.alignment_model,
        str(manifest.short_utterances.alignment_revision),
        str(manifest.short_utterances.decode_consensus),
        str(manifest.short_utterances.maximum_consensus_timing_delta_ms),
        str(manifest.short_utterances.hallucination_silence_threshold),
    )
    node = PlanNode(
        id=verification_id,
        stage=BuildStage.VERIFY_MANUSCRIPT,
        chapter_id=chapter.id,
        fingerprint=fingerprint,
        dependencies=(master_id,),
        output=target.output_root
        / "reports"
        / f"{chapter.id}.manuscript-verification.json",
    )
    nodes.append(node)
    return verification_id, fingerprint


def _synthesis_node(
    manifest: AudiobookManifest,
    target: BuildTarget,
    profile: BackendProfile,
    chapter: Chapter,
    *,
    chapter_key: str,
    approved: dict[tuple[str, str, str], str],
) -> PlanNode:
    parts: list[SpeechChunk | PauseChunk] = []
    occurrences: dict[str, int] = {}
    for item in chapter.segments:
        if isinstance(item, Pause):
            identity = _pause_chunk_id(
                item,
                chapter_key,
                manifest.root,
                position=len(parts) if chapter.explicit_id else None,
            )
            parts.append(PauseChunk(identity, item.milliseconds, item.source))
        else:
            routed = (
                profile
                if target.single_voice
                else _segment_profile(manifest, item, profile)
            )
            _validate_routed_profile(profile, routed, item.speaker)
            parts.extend(
                _plan_speech_chunks(
                    manifest,
                    target,
                    routed,
                    item,
                    chapter_key=chapter_key,
                    occurrences=occurrences,
                    approved=approved,
                )
            )
    _validate_edition_chunks(manifest, profile, chapter.id, parts)
    fingerprint = _chapter_synthesis_identity(parts, manifest, profile, target)
    node = PlanNode(
        id=f"{chapter.id}:synthesize",
        stage=BuildStage.SYNTHESIZE,
        chapter_id=chapter.id,
        fingerprint=fingerprint,
        dependencies=(),
        output=target.output_root / "raw" / f"{chapter.id}.wav",
        chunks=tuple(p.text for p in parts),
        chunk_ids=tuple(p.id for p in parts),
        chunk_sources=tuple(p.source for p in parts if p.source is not None),
        chunk_boundaries=tuple(
            p.boundary
            if isinstance(p, SpeechChunk)
            else ChunkBoundary.EXPLICIT_PAUSE.value
            for p in parts
        ),
        chunk_routes=tuple(
            p.route if isinstance(p, SpeechChunk) else ChunkRoute(None, None)
            for p in parts
        ),
        chunk_short_utterances=tuple(
            p.short if isinstance(p, SpeechChunk) else None for p in parts
        ),
        chunk_attribution_contexts=tuple(
            p.contexts if isinstance(p, SpeechChunk) else () for p in parts
        ),
        chunk_repair_fingerprints=tuple(
            p.repair if isinstance(p, SpeechChunk) else None for p in parts
        ),
    )
    object.__setattr__(node, "_parts", tuple(parts))
    return node


def _pause_chunk_id(
    pause: Pause, chapter_key: str, workspace: Path, *, position: int | None
) -> str:
    if position is not None:
        return _fingerprint(
            "chapter-relative-pause-v1",
            chapter_key,
            str(pause.milliseconds),
            str(position),
        )[:24]
    return _fingerprint(
        "pause-chunk-v2",
        chapter_key,
        str(pause.milliseconds),
        pause.source.path.relative_to(workspace).as_posix(),
        str(pause.source.start_line),
    )[:24]


def _validate_edition_chapters(
    document: NormalizedDocument, profile: BackendProfile
) -> None:
    if edition := profile.tts_markdown:
        known = {chapter.id for chapter in document.chapters}
        if any(chapter not in known for chapter, _ in edition.passages):
            raise ValidationError(
                f"Unknown chapter in TTS Markdown for profile {profile.name}"
            )


def _validate_edition_chunks(
    manifest: AudiobookManifest,
    primary: BackendProfile,
    chapter: str,
    parts: list[SpeechChunk | PauseChunk],
) -> None:
    routed: dict[str, set[str]] = {primary.name: set()}
    for part in parts:
        if isinstance(part, SpeechChunk):
            routed.setdefault(part.route.profile or primary.name, set()).add(part.id)
    # Sharing an edition is explicit. A heading belonging to a different
    # profile is only valid when both profiles point to the same file.
    by_path: dict[Path, set[str]] = {}
    for name, ids in routed.items():
        if edition := manifest.profile(name).tts_markdown:
            by_path.setdefault(edition.path, set()).update(ids)
    checked: set[Path] = set()
    for name in routed:
        edition = manifest.profile(name).tts_markdown
        if edition is None or edition.path in checked:
            continue
        checked.add(edition.path)
        if any(
            anchor == chapter and chunk_id not in by_path[edition.path]
            for anchor, chunk_id in edition.passages
        ):
            raise ValidationError(
                f"Unknown TTS Markdown chunk in {chapter} for profile {name}"
            )


def _chapter_synthesis_identity(
    parts: list[SpeechChunk | PauseChunk],
    manifest: AudiobookManifest,
    primary: BackendProfile,
    target: BuildTarget,
) -> str:
    identities: list[object] = []
    for part in parts:
        if isinstance(part, PauseChunk):
            identities.append(("pause", part.id, part.milliseconds))
            continue
        marker = part.short
        if part.gap_after_ms is not None:
            identities.append(("speech-gap-v2", part.id, part.gap_after_ms))
        identities.append(
            (
                "speech",
                part.id,
                part.request_fingerprint,
                part.boundary,
                asdict(part.route),
                (
                    marker.generation_fingerprint,
                    marker.extraction_fingerprint,
                    marker.evaluation_fingerprint,
                )
                if marker
                else None,
                tuple(asdict(context) for context in part.contexts),
                part.repair,
            )
        )
    return _fingerprint(
        "synthesis-v6",
        json.dumps(identities, sort_keys=True),
        str(_assembly_rate(primary)),
        manifest.book.language,
        manifest.short_utterances.join_fingerprint,
        manifest.short_utterances.selection_fingerprint
        if any(isinstance(p, SpeechChunk) and p.short for p in parts)
        else "",
        phoneme_policy_fingerprint(manifest),
        *(
            f"{edge}:{milliseconds}"
            for edge, milliseconds in (
                ("lead", target.chapter_lead_ms),
                ("tail", target.chapter_tail_ms),
            )
            if milliseconds
        ),
        *(
            f"{boundary}:{pause}"
            for boundary in ("sentence", "paragraph")
            if (pause := target.pause_after(boundary)) is not None
        ),
    )


def _assembly_rate(profile: BackendProfile) -> int:
    if isinstance(profile.options, Drama3Options):
        return 44100
    return (
        24000
        if isinstance(profile.options, ChatterboxOptions)
        else profile.options.sample_rate
    )


def _plan_speech_chunks(
    manifest: AudiobookManifest,
    target: BuildTarget,
    routed: BackendProfile,
    item: SpeechSegment,
    *,
    chapter_key: str,
    occurrences: dict[str, int],
    approved: dict[tuple[str, str, str], str],
) -> Iterator[SpeechChunk]:
    route = ChunkRoute.from_profile(item.speaker, routed)
    limit = _synthesis_chunk_limit(routed.backend, target.chunk_chars)
    if isinstance(routed.options, Drama3Options):
        limit = min(limit, routed.options.text_limit)
    chunks = plan_text_chunks(item.text, limit)
    for index, chunk in enumerate(chunks, start=1):
        base = _stable_chunk_id(item, chunk.text, index, chapter_key=chapter_key)
        occurrence = occurrences.get(base, 0) + 1
        occurrences[base] = occurrence
        identity = (
            base
            if occurrence == 1
            else _fingerprint("duplicate-chunk-v1", base, str(occurrence))[:24]
        )
        request = chunk_request(
            manifest,
            item.chapter_id,
            index=index - 1,
            chunk_id=identity,
            chunk=chunk.text,
            profile=routed,
        )
        edition = routed.tts_markdown
        entry = edition.passages.get((item.chapter_id, identity)) if edition else None
        yield SpeechChunk(
            identity,
            chunk.text,
            item.source,
            item.boundary_after.value if index == len(chunks) else chunk.boundary.value,
            route,
            _short_utterance_marker(chunk.text, manifest),
            item.attribution_context,
            approved.get(
                (identity, hashlib.sha256(chunk.text.encode()).hexdigest(), routed.name)
            ),
            render_fingerprint(request, routed),
            entry.gap_after_ms if entry else None,
        )


def _stable_chunk_id(
    item: SpeechSegment,
    text: str,
    part_index: int,
    *,
    chapter_key: str,
) -> str:
    """Identify synthesized content without depending on its chapter position."""
    return _fingerprint(
        "speech-chunk-v1",
        chapter_key,
        item.speaker,
        item.profile_override or "",
        str(part_index),
        hashlib.sha256(text.encode()).hexdigest(),
    )[:24]


def _stable_chapter_keys(
    document: NormalizedDocument,
    *,
    workspace: Path,
) -> dict[str, str]:
    occurrences: dict[tuple[str, str], int] = {}
    result: dict[str, str] = {}
    for chapter in document.chapters:
        if chapter.explicit_id:
            result[chapter.id] = _fingerprint("explicit-chapter-v1", chapter.id)[:24]
            continue
        path = chapter.source_path.relative_to(workspace).as_posix()
        base = (path, chapter.title.strip().casefold())
        occurrence = occurrences.get(base, 0) + 1
        occurrences[base] = occurrence
        result[chapter.id] = _fingerprint(
            "chapter-content-scope-v1",
            path,
            base[1],
            str(occurrence),
        )[:24]
    return result


def _synthesis_chunk_limit(backend: str, configured: int) -> int:
    if backend.casefold() == "chatterbox-turbo-sglang":
        return min(configured, CHUNK_CHARACTERS)
    if backend.casefold() in {"local", "chatterbox", "chatterbox-local"}:
        return min(configured, CHATTERBOX_CHUNK_CHARACTERS)
    return configured


def effective_chunk_ids(node: PlanNode) -> tuple[str, ...]:
    if node.chunk_ids:
        return node.chunk_ids
    return tuple(
        _fingerprint(
            "legacy-speech-chunk-v1",
            node.chapter_id,
            hashlib.sha256(chunk.encode()).hexdigest(),
        )[:24]
        for chunk in node.chunks
    )


def _short_utterance_marker(
    text: str, manifest: AudiobookManifest
) -> ShortUtteranceMarker | None:
    risk = classify_short_utterance(text, manifest.short_utterances)
    if not risk.risky or risk.reason is None:
        return None
    return ShortUtteranceMarker(
        word_count=risk.word_count,
        reason=risk.reason,
        policy_fingerprint=manifest.short_utterances.fingerprint,
        generation_fingerprint=manifest.short_utterances.generation_fingerprint,
        extraction_fingerprint=manifest.short_utterances.extraction_fingerprint,
        evaluation_fingerprint=manifest.short_utterances.evaluation_fingerprint,
    )


def _primary_profile(
    manifest: AudiobookManifest,
    target_profile: str,
    profile_override: str | None,
) -> BackendProfile:
    if profile_override is not None:
        return manifest.profile(profile_override)
    if manifest.characters:
        return manifest.profile_for_speaker(
            "narrator",
            fallback_profile=target_profile,
        )
    return manifest.profile(target_profile)


def profile_from_route(
    manifest: AudiobookManifest,
    route: ChunkRoute,
    default_profile: BackendProfile,
) -> BackendProfile:
    profile = (
        manifest.profile(route.profile)
        if route.profile is not None
        else default_profile
    )
    options = profile.options
    if not isinstance(options, ChatterboxOptions) or route.profile is None:
        return profile
    return replace(
        profile,
        options=replace(
            options,
            cfg_weight=route.cfg_weight,
            exaggeration=route.exaggeration,
            seed=route.seed,
        ),
    )


def _speaker_profile(
    manifest: AudiobookManifest,
    speaker: str,
    primary: BackendProfile,
) -> BackendProfile:
    if speaker == "narrator" or not manifest.characters:
        return primary
    return manifest.profile_for_speaker(speaker, fallback_profile=primary.name)


def _segment_profile(
    manifest: AudiobookManifest, item: SpeechSegment, primary: BackendProfile
) -> BackendProfile:
    return (
        manifest.profile(item.profile_override)
        if item.profile_override is not None
        else _speaker_profile(manifest, item.speaker, primary)
    )


def _validate_routed_profile(
    primary: BackendProfile,
    routed: BackendProfile,
    speaker: str,
) -> None:
    if routed.backend != primary.backend or routed.executor != primary.executor:
        raise ValidationError(
            f"Speaker {speaker!r} profile must use {primary.backend}/{primary.executor}"
        )
    primary_options = primary.options
    routed_options = routed.options
    if (
        isinstance(primary_options, ChatterboxOptions)
        and isinstance(routed_options, ChatterboxOptions)
        and routed_options.device != primary_options.device
    ):
        raise ValidationError(
            f"Speaker {speaker!r} profile must use Chatterbox device "
            f"{primary_options.device!r}"
        )


def _attribution_findings(
    manifest: AudiobookManifest,
    chapters: tuple[Chapter, ...],
    primary: BackendProfile,
) -> tuple[AttributionFinding, ...]:
    if not manifest.characters or manifest.dialogue.attribution_assistance == "off":
        return ()
    findings: list[AttributionFinding] = []
    previous: SpeechSegment | None = None
    for chapter in chapters:
        previous = None
        for item in chapter.segments:
            if not isinstance(item, SpeechSegment):
                continue
            _ = manifest.character(item.speaker)
            if _looks_like_dialogue(item.text) and not item.speaker_explicit:
                findings.append(
                    AttributionFinding(
                        code="unrouted-dialogue",
                        speaker="narrator",
                        message=(
                            "Quoted speech has no character route and uses narrator"
                        ),
                        suggestion=(
                            "Add <!-- yakbox:speech:speaker name=... --> before "
                            "the paragraph or retain audible speaker attribution"
                        ),
                        source=item.source,
                    )
                )
            if (
                item.speaker_explicit
                and item.speaker != "narrator"
                and _word_count(item.text) <= manifest.dialogue.short_utterance_words
            ):
                findings.append(
                    AttributionFinding(
                        code="short-dialogue",
                        speaker=item.speaker,
                        message=(
                            "Short isolated dialogue may synthesize unnaturally or "
                            "lose speaker clarity"
                        ),
                        suggestion=(
                            "Expand the spoken turn or retain a brief natural "
                            "attribution beat"
                        ),
                        source=item.source,
                    )
                )
            if _shared_voice_transition(manifest, previous, item, primary):
                findings.append(
                    AttributionFinding(
                        code="shared-voice-transition",
                        speaker=item.speaker,
                        message=(
                            "Adjacent characters use the same logical voice and may "
                            "be hard to distinguish"
                        ),
                        suggestion="Retain a natural speaker tag at this transition",
                        source=item.source,
                    )
                )
            previous = item
    return tuple(findings)


def _shared_voice_transition(
    manifest: AudiobookManifest,
    previous: SpeechSegment | None,
    current: SpeechSegment,
    primary: BackendProfile,
) -> bool:
    if (
        previous is None
        or previous.speaker in {current.speaker, "narrator"}
        or current.speaker == "narrator"
    ):
        return False
    previous_profile = _segment_profile(manifest, previous, primary)
    current_profile = _segment_profile(manifest, current, primary)
    return previous_profile.voice == current_profile.voice


def _looks_like_dialogue(text: str) -> bool:
    return DIALOGUE_QUOTE_PATTERN.search(text) is not None or text.lstrip().startswith(
        ('"', "\u201c", "\u2018")
    )


def _word_count(text: str) -> int:
    return len(re.findall(r"[\w\u2019'-]+", text, flags=re.UNICODE))


def _validate_attribution_policy(
    manifest: AudiobookManifest,
    findings: tuple[AttributionFinding, ...],
) -> None:
    if manifest.dialogue.attribution_assistance != "error" or not findings:
        return
    raise ValidationError(
        f"Attribution assistance found {len(findings)} issue(s); "
        f"first: {findings[0].message}"
    )


def shard_plan(plan: BuildPlan, count: int) -> tuple[tuple[PlanNode, ...], ...]:
    if count < 1:
        raise ValueError("Shard count must be at least 1")
    chapter_ids = list(dict.fromkeys(node.chapter_id for node in plan.nodes))
    assignments: list[list[str]] = [[] for _ in range(min(count, len(chapter_ids)))]
    for index, chapter_id in enumerate(chapter_ids):
        assignments[index % len(assignments)].append(chapter_id)
    return tuple(
        tuple(node for node in plan.nodes if node.chapter_id in chapter_set)
        for chapter_set in (set(items) for items in assignments)
    )


def select_chapters(
    chapters: tuple[Chapter, ...], selector: str | None
) -> tuple[Chapter, ...]:
    if selector is None:
        return chapters
    selected: set[str] = set()
    for raw_term in selector.split(","):
        term = raw_term.strip()
        if not term:
            raise ValueError("Chapter selector contains an empty term")
        matches = _match_chapter_term(chapters, term)
        if not matches:
            options = get_close_matches(term, [chapter.id for chapter in chapters], n=3)
            hint = (
                f" Try {', '.join(options)}."
                if options
                else " Run yakbox project chapters."
            )
            raise ValueError(f"No chapter matches {term!r}.{hint}")
        selected.update(chapter.id for chapter in matches)
    return tuple(chapter for chapter in chapters if chapter.id in selected)


def _match_chapter_term(
    chapters: tuple[Chapter, ...], term: str
) -> tuple[Chapter, ...]:
    if exact := tuple(chapter for chapter in chapters if chapter.id == term):
        return exact
    if match := re.fullmatch(r"(\d+)-(\d+)", term):
        start, end = (int(value) for value in match.groups())
        if start > end:
            raise ValueError(f"Chapter range starts after it ends: {term}")
        matches = tuple(
            chapter for chapter in chapters if start <= chapter.order <= end
        )
        if len(matches) != end - start + 1:
            raise ValueError(f"Chapter range includes unavailable chapters: {term}")
        return matches
    if term.isdecimal():
        order = int(term)
        return tuple(chapter for chapter in chapters if chapter.order == order)
    return tuple(
        chapter for chapter in chapters if term.casefold() in chapter.title.casefold()
    )


def _fingerprint(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        encoded = part.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()
