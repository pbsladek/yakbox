"""Estimate durable output and peak temporary disk use before rendering."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from yakbox.audio.inspect import inspect_audio
from yakbox.audiobook.chapter_cues import chapter_voice_mix
from yakbox.audiobook.manifest import (
    AudiobookManifest,
    BackendProfile,
    BuildTarget,
    FakeOptions,
)
from yakbox.audiobook.planner import (
    BuildPlan,
    BuildStage,
    PauseChunk,
    PlanNode,
    SpeechChunk,
    profile_from_route,
)
from yakbox.audiobook.sources import Chapter, NormalizedDocument
from yakbox.errors import ArtifactError

_STORAGE_BYTES_PER_CHARACTER = 16_000
_STORAGE_BYTES_PER_CHAPTER_FLOOR = 256 * 1024
_PCM_BYTES_PER_SAMPLE = 3
_WAV_HEADER_ALLOWANCE = 128


@dataclass(frozen=True, slots=True)
class StorageEstimate:
    output_bytes: int
    temporary_bytes: int


@dataclass(frozen=True, slots=True)
class _ChapterAudio:
    speech_bytes: int
    pause_seconds: float
    edge_seconds: float
    raw_rate: int
    channels: int
    voice_mix: bool

    @property
    def silence_seconds(self) -> float:
        return self.pause_seconds + self.edge_seconds

    def raw_pcm_bytes(self, seconds: float, *, channels: int = 1) -> int:
        return _pcm_bytes(seconds, self.raw_rate, channels, _PCM_BYTES_PER_SAMPLE)


def estimate_storage(
    manifest: AudiobookManifest,
    document: NormalizedDocument,
    plan: BuildPlan,
    target: BuildTarget,
    profile: BackendProfile,
    *,
    pending: tuple[PlanNode, ...],
) -> StorageEstimate:
    """Sum pending outputs and reserve room for the largest serial scratch stage."""
    stages: dict[str, set[BuildStage]] = defaultdict(set)
    for node in pending:
        stages[node.chapter_id].add(node.stage)
    chapters = {chapter.id: chapter for chapter in document.chapters}
    durations: dict[Path, float] = {}
    output = scratch = 0
    for node in plan.nodes:
        if node.stage is not BuildStage.SYNTHESIZE or node.chapter_id not in stages:
            continue
        audio = _chapter_audio(manifest, target, profile, node)
        estimate = _estimate_chapter(
            manifest,
            chapters[node.chapter_id],
            target,
            audio,
            stages[node.chapter_id],
            durations=durations,
        )
        output += estimate.output_bytes
        scratch = max(scratch, estimate.temporary_bytes)
    return StorageEstimate(output, scratch)


def _chapter_audio(
    manifest: AudiobookManifest,
    target: BuildTarget,
    profile: BackendProfile,
    node: PlanNode,
) -> _ChapterAudio:
    parts = tuple(node.iter_parts())
    speech = tuple(part for part in parts if isinstance(part, SpeechChunk))
    mix = chapter_voice_mix(
        manifest, target, tuple(part.route.speaker for part in speech)
    )
    rates = {
        _synthesis_rate(profile_from_route(manifest, part.route, profile))
        for part in speech
    }
    return _ChapterAudio(
        speech_bytes=max(
            _STORAGE_BYTES_PER_CHAPTER_FLOOR,
            sum(len(part.text) for part in speech) * _STORAGE_BYTES_PER_CHARACTER,
        ),
        pause_seconds=sum(
            part.milliseconds for part in parts if isinstance(part, PauseChunk)
        )
        / 1_000,
        edge_seconds=(target.chapter_lead_ms + target.chapter_tail_ms) / 1_000,
        raw_rate=next(iter(rates)) if len(rates) == 1 else _synthesis_rate(profile),
        channels=2 if mix.stereo else 1,
        voice_mix=mix.active,
    )


def _estimate_chapter(
    manifest: AudiobookManifest,
    chapter: Chapter,
    target: BuildTarget,
    audio: _ChapterAudio,
    stages: set[BuildStage],
    *,
    durations: dict[Path, float],
) -> StorageEstimate:
    output = audio.speech_bytes
    scratch = 0
    if BuildStage.SYNTHESIZE in stages:
        output += audio.raw_pcm_bytes(audio.silence_seconds)
        scratch = audio.raw_pcm_bytes(audio.pause_seconds)
    if stages.isdisjoint({BuildStage.MASTER, BuildStage.ENCODE_MP3}):
        return StorageEstimate(output, scratch)
    master_pending = BuildStage.MASTER in stages
    inserted, assets = _cue_durations(
        manifest, chapter, durations, include_overlays=master_pending
    )
    seconds = audio.silence_seconds + inserted
    if master_pending:
        rate = target.wav_sample_rate if target.mastering else audio.raw_rate
        width = (target.wav_bit_depth or 24) // 8
        output += _pcm_bytes(seconds, rate, audio.channels, width)
        scratch = max(scratch, _mix_scratch_bytes(audio, inserted, assets))
    if BuildStage.ENCODE_MP3 in stages:
        bitrate = (
            320
            if target.mp3_quality is not None
            else int(target.mp3_bitrate.removesuffix("k"))
        )
        output += math.ceil(seconds * bitrate * 1_000 / 8)
    return StorageEstimate(output, scratch)


def _mix_scratch_bytes(
    audio: _ChapterAudio, inserted: float, assets: tuple[float, ...]
) -> int:
    source_bytes = (
        audio.speech_bytes * audio.channels
        + audio.raw_pcm_bytes(audio.silence_seconds, channels=audio.channels)
        + _WAV_HEADER_ALLOWANCE
    )
    scratch = source_bytes if audio.voice_mix else 0
    if assets:
        scratch += source_bytes + audio.raw_pcm_bytes(inserted, channels=audio.channels)
        scratch += sum(
            audio.raw_pcm_bytes(seconds, channels=audio.channels)
            + _WAV_HEADER_ALLOWANCE
            for seconds in assets
        )
    return scratch


def _cue_durations(
    manifest: AudiobookManifest,
    chapter: Chapter,
    durations: dict[Path, float],
    *,
    include_overlays: bool,
) -> tuple[float, tuple[float, ...]]:
    inserted = 0.0
    assets: dict[Path, float] = {}
    for marker in chapter.audio_cues:
        cue = manifest.audio_cue(marker.name)
        if cue.mode != "insert" and not include_overlays:
            continue
        if cue.path not in durations:
            inspection = inspect_audio(cue.path)
            if not inspection.valid:
                raise ArtifactError(f"Audio cue {cue.name} is invalid")
            durations[cue.path] = inspection.duration_seconds
        duration = durations[cue.path]
        assets[cue.path] = duration
        if cue.mode == "insert":
            inserted += duration
    return inserted, tuple(assets.values())


def _synthesis_rate(profile: BackendProfile) -> int:
    return (
        profile.options.sample_rate
        if isinstance(profile.options, FakeOptions)
        else 24_000
    )


def _pcm_bytes(seconds: float, rate: int, channels: int, width: int) -> int:
    return math.ceil(seconds * rate) * channels * width
